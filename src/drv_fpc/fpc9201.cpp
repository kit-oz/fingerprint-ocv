/*
Copyright (C) 2022  pom@vro.life

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/
#include <netinet/in.h>
#include <sys/types.h>
#include <pwd.h>
#include <syslog.h>

#include <cstring>
#include <cstdio>
#include <ios>
#include <memory>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <functional>
#include <unistd.h>
#include <vector>
#include <list>
#include <fstream>
#include <sstream>
#include <filesystem>

#include <libusb-1.0/libusb.h>
#include <openssl/sha.h>
#include <openssl/ssl.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/aes.h>

#ifdef USE_HIGHGUI
#include <opencv2/highgui.hpp>
#endif

#include <jinx/async.hpp>
#include <jinx/logging.hpp>
#include <jinx/macros.hpp>
#include <jinx/queue.hpp>
#include <jinx/raii.hpp>
#include <jinx/usb/usb.hpp>

#include "async.hpp"
#include "crypto.hpp"
#include "fpcbio.hpp"
#include "fpc9201.hpp"
#include "manager.hpp"
#include "fingerprint.hpp"

#define CTRL_HOST_TO_DEVICE 0x40
#define CTRL_DEVICE_TO_HOST 0xC0
#define SENSOR_WIDTH 112
#define SENSOR_HEIGHT 88

namespace  fpc9201 {

using namespace jinx;
using namespace jinx::usb;
using namespace jinx::dbus;
using namespace jinx::openssl;
using namespace fpcbio;
using namespace fpc;

JINX_RAII_SIMPLE_OBJECT(HeapBuffer, unsigned char, ::free); // NOLINT

typedef std::shared_ptr<BIOPipe> BIOPipePtr;

struct FPCEvent
{
    enum {
        Initial,
        TLS_Ready,
        FPC_Event,
        FPP_StartSensor,
        FPP_StopSensor,
        FPP_FingerDown,
        FPP_Image,
        FPP_EnrollVerifyStop,
        FPP_IdleTimeout
    } _type;
    struct fpc_event _ev;
    std::vector<FPCBuffer> _buffers{};
    uint64_t _generation{0};
};

static void start(fingerpp::Manager* manager, fingerpp::USBDeviceInfo* info, USBDeviceHandle&& handle);

[[noreturn]] static void fatal_restart(const char* context, const error::Error& error)
{
    syslog(LOG_AUTH | LOG_ERR, "%s: %s (%d), exiting for clean restart",
           context, error.message(), error.value());
    _exit(1);
}

static
cv::Mat load_data_and_proc(const std::vector<unsigned char>& pixels)
{
    cv::Mat raw{cv::Size{112, 88}, CV_8UC1};
    memcpy(raw.data, pixels.data(), pixels.size());

    cv::Mat eqh{cv::Size{112, 88}, CV_8UC1};
    cv::equalizeHist(raw, eqh);

    cv::Mat gam{cv::Size(112, 88), CV_8UC1};
    cvext::gamma<unsigned char>(eqh, gam, 1.5);

    cv::Mat img{cv::Size(224, 176), CV_8UC1};
    cv::resize(gam, img, {224, 176});
    return img;
}

struct DeviceState
{
    bool _finger_present{};
    bool _finger_needed{};
};

// class WorkerUI : public DBusObject
// {
// public:
//     WorkerUI() = default;

//     auto& operator() ()
//     {
//         add_node("/EnrollVerify", [&](DBusNode& node){
//             node.add_interface("life.vro.EnrollVerify", [&](DBusInterface& iface){
//                 iface.add_property("fingerprint", "s", "read");
//                 iface.add_property("fingerprint", "s", "read");
//             });
//         });
//         return *this;
//     }
// };

class IdleTimer : public AsyncRoutine {
    Queue<std::queue<FPCEvent>>* _image_queue{};
    uint64_t _generation{};
    async::Sleep _sleep{};
    Queue<std::queue<FPCEvent>>::Put _put_image{};

public:
    IdleTimer& operator()(
        Queue<std::queue<FPCEvent>>* image_queue,
        std::chrono::seconds timeout,
        uint64_t generation)
    {
        _image_queue = image_queue;
        _generation = generation;
        _sleep(timeout);
        async_start(&IdleTimer::wait);
        return *this;
    }

protected:
    Async handle_error(const error::Error&) override {
        return async_return();
    }

    Async wait() {
        return *this / _sleep / &IdleTimer::fire;
    }

    Async fire() {
        FPCEvent event{FPCEvent::FPP_IdleTimeout, {}, {}};
        event._generation = _generation;
        return *this / _put_image(_image_queue, std::move(event)) / &IdleTimer::async_return;
    }
};

class WorkerEnrollVerify : public AsyncRoutine {
    fingerpp::Manager* _manager{};
    DeviceState* _device_state{};
    Queue<std::queue<FPCEvent>>* _event_queue{};
    Queue<std::queue<FPCEvent>>* _image_queue{};

    Fingerprint _fingerprint{};
    std::string _dbus_path{};

    FingerprintStorage* _storage{};

    bool _verify{};
    int _stage{};
    std::function<void()> _on_finish{};

    TaskPtr _idle_timer{};
    std::chrono::seconds _idle_timeout{0};
    uint64_t _idle_generation{0};

    Queue<std::queue<FPCEvent>>::Put _put_event{};
    Queue<std::queue<FPCEvent>>::Get _get_image{};

    AsyncDBusSend _send_signal{};

public:
    WorkerEnrollVerify& operator ()(
        fingerpp::Manager* manager,
        DeviceState* device_state,
        Queue<std::queue<FPCEvent>>* event_queue,
        Queue<std::queue<FPCEvent>>* image_queue,
        const std::string& user,
        const std::string& name,
        const std::string& dbus_path,
        FingerprintStorage* storage,
        bool verify,
        std::function<void()> on_finish
    ) {
        _manager = manager;
        _device_state = device_state;
        _event_queue = event_queue;
        _image_queue = image_queue;
        _fingerprint._user = user;
        _fingerprint._name = name;
        _fingerprint._fingerprint.release();
        _fingerprint._mask.release();
        _dbus_path = dbus_path;
        _storage = storage;

        _verify = verify;
        _stage = 0;
        _idle_timeout = std::chrono::seconds(GET_OPTION(size_t, "idle-timeout"));
        _on_finish = std::move(on_finish);

        syslog(LOG_AUTH | LOG_INFO, "%s start: %s/%s", _verify ? "verify" : "enroll", user.c_str(), name.c_str());

        async_start(&WorkerEnrollVerify::enroll);
        return *this;
    }

protected:
    void reset_idle_timer() {
        if (_idle_timer != nullptr) {
            async_cancel(_idle_timer) >> JINX_IGNORE_RESULT;
            _idle_timer.reset();
        }
        ++ _idle_generation;
        if (_idle_timeout.count() > 0) {
            _idle_timer = task_new<IdleTimer>(_image_queue, _idle_timeout, _idle_generation);
        }
    }

    void async_finalize() noexcept override {
        if (_idle_timer != nullptr) {
            async_cancel(_idle_timer) >> JINX_IGNORE_RESULT;
            _idle_timer.reset();
        }
        _get_image.reset();
        _put_event.reset();
        _fingerprint._name.clear();
        _fingerprint._fingerprint.release();
        _fingerprint._mask.release();
        if (_on_finish) {
            auto on_finish = std::move(_on_finish);
            on_finish();
        }
        AsyncRoutine::async_finalize();
    }

    Async handle_error(const error::Error& error) override {
        auto state = AsyncRoutine::handle_error(error);
        if (state == ControlState::Raise) {
            if (error.category() == category_awaitable()
                and error.as<ErrorAwaitable>() == ErrorAwaitable::Cancelled)
            {
                return async_return();
            }
            syslog(LOG_AUTH | LOG_WARNING, "enroll/verify task error: %s (%d)",
                   error.message(), error.value());
            return async_return();
        }
        return state;
    }

    Async enroll() {
        _device_state->_finger_needed = true;
        _device_state->_finger_present = false;
        _image_queue->reset();
        reset_idle_timer();
        return *this / _put_event(_event_queue, FPCEvent{FPCEvent::FPP_StartSensor, {}, {}}) / &WorkerEnrollVerify::wait_image;
    }

    Async wait_image() {
        return *this / _get_image(_image_queue) / &WorkerEnrollVerify::parse_image;
    }

    Async parse_image() { // NOLINT
        auto& event = _get_image.get_result();
        if (event._type == FPCEvent::FPP_IdleTimeout) {
            if (event._generation != _idle_generation) {
                return wait_image();
            }
            _idle_timer.reset();
            _device_state->_finger_present = false;
            _device_state->_finger_needed = true;
            syslog(LOG_AUTH | LOG_INFO, "%s idle timeout (%zu s), disarming sensor",
                   _verify ? "verify" : "enroll", _idle_timeout.count());
            return *this / _put_event(_event_queue, FPCEvent{FPCEvent::FPP_StopSensor, {}, {}}) / &WorkerEnrollVerify::async_return;
        } else if (event._type == FPCEvent::FPP_FingerDown) {
            _device_state->_finger_present = true;
            reset_idle_timer();
            
        } else if (event._type == FPCEvent::FPP_Image) {
            std::vector<unsigned char> pixels{};
            pixels.reserve(10000);
            size_t skip = 12;

            for (auto& buf : event._buffers) {
                auto size = std::min(buf->size(), skip);
                if (size > 0) {
                    buf->consume(size).abort_on(Failed_, "buffer overflow");
                    skip -= size;
                }

                auto iobuf = buf->slice_for_consumer();
                if (iobuf.size() == 0) {
                    continue;
                }
                
                size = pixels.size();
                pixels.resize(size + iobuf.size());
                memcpy(pixels.data() + size, iobuf.data(), iobuf.size());
                buf->consume(iobuf.size()).abort_on(Failed_, "buffer overflow");
            }

            assert(pixels.size() == (SENSOR_WIDTH * SENSOR_HEIGHT));

            cv::Mat partial = load_data_and_proc(pixels);

#ifdef USE_HIGHGUI
            bool debug = GET_OPTION(bool, "debug");

            if (debug and not _fingerprint._fingerprint.empty()) {
                cv::imshow("fingerprint", _fingerprint._fingerprint);
                cv::imshow("mask", _fingerprint._mask);
            }

            if (debug) {
                cv::imshow("partial", partial);
            }

            if (debug) {
                cv::waitKey(50);
            }
#endif
            if (_verify) {
                bool ret = false;
                _storage->foreach(_fingerprint._user, [&](auto& fingerprint){
                    if (not Fingerprint::is_any(_fingerprint._name) and _fingerprint._name != fingerprint._name) {
                        return false;
                    }
                    cvext::MatchStats stats{};
                    ret = fingerprint.match(
                        partial,
                        GET_OPTION(float, "min-score"),
                        GET_OPTION(bool, "filter-before-ssim"),
                        &stats);

                    syslog(LOG_AUTH | LOG_INFO,
                           "verify %s: match=%d model=%s good=%d inl=%d ov=%.2f sc=%.3f %s",
                           fingerprint._name.c_str(),
                           ret ? 1 : 0,
                           stats.transform.model != nullptr ? stats.transform.model : "-",
                           stats.transform.good_matches,
                           stats.transform.inliers,
                           stats.overlap_ratio,
                           stats.score,
                           stats.failure != nullptr ? stats.failure : "ok");
                    return ret; // return 'true' to break loop
                });

                std::cout << "verify " << ret << std::endl;

                if (ret) {
                    return send_signal("verify-match", TRUE);
                }

                return send_signal("verify-retry-scan", FALSE);

            }
            cvext::MergeStats merge_stats{};
            auto ret = _fingerprint.merge(partial, &merge_stats);

            if (not ret) {
                syslog(LOG_AUTH | LOG_INFO,
                       "enroll merge rejected: %s (model=%s good=%d inl=%d overlap=%.2f score=%.3f)",
                       merge_stats.failure != nullptr ? merge_stats.failure : "unknown",
                       merge_stats.transform.model != nullptr ? merge_stats.transform.model : "-",
                       merge_stats.transform.good_matches,
                       merge_stats.transform.inliers,
                       merge_stats.overlap_ratio,
                       merge_stats.overlap_score);
                return send_signal("enroll-remove-and-retry", FALSE);
            }
            
            auto num_pixels = _fingerprint.total();
            syslog(LOG_AUTH | LOG_INFO,
                   "enroll merge accepted: area=%zu model=%s good=%d inl=%d overlap=%.2f score=%.3f",
                   num_pixels,
                   merge_stats.transform.model != nullptr ? merge_stats.transform.model : "-",
                   merge_stats.transform.good_matches,
                   merge_stats.transform.inliers,
                   merge_stats.overlap_ratio,
                   merge_stats.overlap_score);

            auto min_area = GET_OPTION(size_t, "min-area");

            auto rate =  (double)num_pixels / min_area;

            std::cout << rate << std::endl;

            if (num_pixels < min_area) {
                int current_stage = (int)(rate * 10);
                if (_stage < current_stage) {
                    _stage += 1;
                    return send_signal("enroll-stage-passed", FALSE);
                }
                return send_signal("enroll-remove-and-retry", FALSE);
            }
            std::cout << "completed" << std::endl;
            _storage->insert_or_update(std::move(_fingerprint));
            _storage->save();
            return send_signal("enroll-completed", TRUE);

        } else if (event._type == FPCEvent::FPP_EnrollVerifyStop) {
            return *this / _put_event(_event_queue, FPCEvent{FPCEvent::FPP_StopSensor, {}, {}}) / &WorkerEnrollVerify::async_return;
        }
        return wait_image();
    }

    Async send_signal(const char* status, dbus_bool_t async_return) {
        AsyncDBusMessage signal{
            dbus_message_new_signal(_dbus_path.c_str(), "net.reactivated.Fprint.Device", _verify ? "VerifyStatus" : "EnrollStatus")
        };
        
        DBusMessageIter iter{};
        dbus_message_iter_init_append(signal, &iter);
        dbus_message_iter_append_basic(&iter, DBUS_TYPE_STRING, &status);
        dbus_message_iter_append_basic(&iter, DBUS_TYPE_BOOLEAN, &async_return);
        
        auto next_step = async_return == TRUE ? &WorkerEnrollVerify::stop : &WorkerEnrollVerify::wait_image;
        if (async_return != TRUE) {
            reset_idle_timer();
        }
        
        return *this
            / _send_signal(_manager->get_dbus().get_connection(), signal)
            / next_step;
    }

    Async stop() {
        return *this / _put_event(_event_queue, FPCEvent{FPCEvent::FPP_StopSensor, {}, {}}) / &WorkerEnrollVerify::async_return;
    }
};

struct MessageData {
    std::string _username{};

    static void release(void* data) {
        delete reinterpret_cast<MessageData*>(data);
    }

    static dbus_int32_t get_slot() {
        static dbus_int32_t slot = -1;
        if (slot == -1) {
            auto ret = dbus_message_allocate_data_slot(&slot);
            if (ret == FALSE) {
                jinx_log_error() << "out of memory\n";
                throw std::runtime_error("unable to allocate D-Bus message data slot");
            }
        }
        return slot;
    }

    static MessageData* get_data(DBusMessage* msg) {
        auto* data = dbus_message_get_data(msg, get_slot());
        return reinterpret_cast<MessageData*>(data);
    }
};

class WorkerListen : public AsyncRoutine, private jinx::Queue2<std::queue<AsyncDBusMessage>>::CallbackPut {
    typedef jinx::Queue2<std::queue<AsyncDBusMessage>> QueueType;

    AsyncDBusConnection _connection{};
    QueueType* _message_queue{};

    std::string _rule{};
    std::string _match_interface{};
    std::string _match_member{};

    AsyncDBusMessage _pending_message{};

    AsyncDBusSendWithReply _send_message{};

public:
    WorkerListen& operator ()(
        AsyncDBusConnection& conn,
        QueueType* queue,
        const std::string& rule,
        const std::string& match_interface = {},
        const std::string& match_member = {}
    ) {
        _connection = conn;
        _message_queue = queue;
        _rule = rule;
        _match_interface = match_interface;
        _match_member = match_member;

        async_start(&WorkerListen::add_match);
        return *this;
    }
    
    Async handle_error(const error::Error& error) override {
        return async_return();
    }
    
    void async_finalize() noexcept override {
        dbus_connection_remove_filter(_connection, filter_signal, this);
        AsyncRoutine::async_finalize();
    }

    Async add_match() {
        AsyncDBusMessage msg{
            dbus_message_new_method_call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "AddMatch")
        };
        DBusMessageIter args{};
        dbus_message_iter_init_append(msg, &args);
        const char* string = _rule.c_str();
        dbus_message_iter_append_basic(&args, DBUS_TYPE_STRING, &string);
        return *this / _send_message(_connection, msg, std::chrono::seconds(30)) / &WorkerListen::post;
    }

    Async post() {
        auto& reply = _send_message.get_result();
        if (dbus_message_get_type(reply) == DBUS_MESSAGE_TYPE_ERROR) {
            jinx_log_error() << "AddWatch(" << _rule << ") failed: " << dbus_message_get_error_name(reply) << std::endl;
            return async_throw(ErrorAsyncDBus::failed);
        }
        dbus_connection_add_filter(_connection, filter_signal, this, nullptr);
        async_start(&WorkerListen::exit);
        return this->async_suspend();
    }

    Async exit() {
        AsyncDBusMessage msg{
            dbus_message_new_method_call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "RemoveMatch")
        };
        DBusMessageIter args{};
        dbus_message_iter_init_append(msg, &args);
        const char* string = _rule.c_str();
        dbus_message_iter_append_basic(&args, DBUS_TYPE_STRING, &string);
        return *this / _send_message(_connection, msg, std::chrono::seconds(30)) / &WorkerListen::async_return;
    }

    AsyncDBusMessage queue2_put() override {
        return std::move(_pending_message);
    }

    void queue2_cancel_pending_put() override {
        this->async_resume(make_error(ErrorAwaitable::Cancelled)) >> JINX_IGNORE_RESULT;
    }

    static DBusHandlerResult filter_signal(DBusConnection* conn, DBusMessage* msg, void* data) {
        if (dbus_message_get_type(msg) != DBUS_MESSAGE_TYPE_SIGNAL) {
            return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
        }
        auto* self = reinterpret_cast<WorkerListen*>(data);
        const auto* iface = dbus_message_get_interface(msg);
        const auto* member = dbus_message_get_member(msg);
        if ((not self->_match_interface.empty()
                and (iface == nullptr or self->_match_interface != iface))
            or (not self->_match_member.empty()
                and (member == nullptr or self->_match_member != member)))
        {
            return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
        }
        self->async_resume() >> JINX_IGNORE_RESULT;
        
        self->_pending_message.reset(msg);
        self->_pending_message.ref();
        if (self->_message_queue->put(self).is_not(Queue2Status::Error)) {
            return DBUS_HANDLER_RESULT_HANDLED;
        }
        self->_pending_message.reset();
        return DBUS_HANDLER_RESULT_NEED_MEMORY;
    }
};

class WorkerDevice : public AsyncDBusObject {
    Queue<std::queue<FPCEvent>>* _event_queue{};
    Queue<std::queue<FPCEvent>>* _image_queue{};
    fingerpp::Manager* _manager{};
    FingerprintStorage* _storage{};
    std::string _dbus_path{};

    bool _claimed{};
    bool _release_claim_pending{};
    std::string _claimed_sender{};
    std::string _claimed_user{};

    TaskPtr _enroll_verify_task{};
    std::shared_ptr<bool> _verify_finished{};
    TaskPtr _name_owner_chaged_task{};
    TaskPtr _sleep_listener_task{};

    std::string _device_name{};
    int _num_enroll_stages{};
    std::string _scan_type{};

    DeviceState _device_state{};

    AsyncDBusSend _send_message{};
    AsyncDBusSendWithReply _send_with_reply{};
    Queue<std::queue<FPCEvent>>::Put _put_image{};

    void clear_claim() {
        if (_name_owner_chaged_task != nullptr) {
            _name_owner_chaged_task->resume({}) >> JINX_IGNORE_RESULT;
            _name_owner_chaged_task.reset();
        }
        _claimed = false;
        _claimed_sender.clear();
        _claimed_user.clear();
        _release_claim_pending = false;
    }

    void cleanup_finished_verify() {
        if (_verify_finished != nullptr and *_verify_finished) {
            _verify_finished.reset();
            _enroll_verify_task.reset();
            if (_release_claim_pending) {
                clear_claim();
            }
        }
    }

public:
    WorkerDevice() = default;

    auto& operator ()(
        Queue<std::queue<FPCEvent>>* event_queue,
        Queue<std::queue<FPCEvent>>* image_queue,
        fingerpp::Manager* manager, 
        FingerprintStorage* storage,
        const std::string& device_id) 
    {
        _event_queue = event_queue;
        _image_queue = image_queue;
        _manager = manager;
        _storage = storage;
        _dbus_path = manager->register_device();

        add_node(_dbus_path, [&](AsyncDBusNode& node){
            node.add_interface("net.reactivated.Fprint.Device", [&](AsyncDBusInterface& iface){
                iface.add_method("ListEnrolledFingers", "s", "as", &WorkerDevice::list_enrolled_fingers);
                iface.add_method("DeleteEnrolledFingers", "s", "", &WorkerDevice::delete_enrolled_fingers);
                iface.add_method("DeleteEnrolledFingers2", "", "", &WorkerDevice::delete_enrolled_fingers2);
                iface.add_method("DeleteEnrolledFinger", "s", "", &WorkerDevice::delete_enrolled_finger);

                iface.add_method("Claim", "s", "", &WorkerDevice::claim);
                iface.add_method("Release", "", "", &WorkerDevice::release);

                iface.add_method("VerifyStart", "s", "", &WorkerDevice::enroll_verify_start);
                iface.add_method("VerifyStop", "", "", &WorkerDevice::enroll_verify_stop);

                iface.add_signal("VerifyFingerSelected", "s");
                iface.add_signal("VerifyStatus", "sb");

                iface.add_method("EnrollStart", "s", "", &WorkerDevice::enroll_verify_start);
                iface.add_method("EnrollStop", "", "", &WorkerDevice::enroll_verify_stop);

                iface.add_signal("EnrollStatus", "sb");

                iface.add_property("name", "s", "read");
                iface.add_property("num-enroll-stages", "i", "read");
                iface.add_property("scan-type", "s", "read");
                iface.add_property("finger-present", "b", "read");
                iface.add_property("finger-needed", "b", "read");
            });
        });

        add_method("org.freedesktop.DBus", "NameOwnerChanged", "sss", &WorkerDevice::name_owner_changed);
        add_method("org.freedesktop.login1.Manager", "PrepareForSleep", "b", &WorkerDevice::prepare_for_sleep);

        _device_name = device_id;
        _scan_type = "press";
        _num_enroll_stages = 10;
        _device_state._finger_present = false;
        _device_state._finger_needed = true;

        // _enroll_task = manager->task_new<WorkerEnroll>(
        //     manager->get_dbus().get_connection(), 
        //     &_device_state, 
        //     _event_queue, 
        //     _image_queue, 
        //     _claimed_user, "a", _dbus_path, &_storage);

        AsyncDBusObject::operator()(_manager->get_dbus().get_connection());
        return *this;
    }

protected:

    Async init() override {
        _sleep_listener_task = task_new<WorkerListen>(
            _connection,
            get_message_queue(),
            "type='signal',interface='org.freedesktop.login1.Manager',member='PrepareForSleep'",
            "org.freedesktop.login1.Manager",
            "PrepareForSleep");
        return AsyncDBusObject::init();
    }

    void async_finalize() noexcept override {
        _manager->unregister_device(_dbus_path);
        if (_enroll_verify_task != nullptr) {
            async_cancel(_enroll_verify_task) >> JINX_IGNORE_RESULT;
            _enroll_verify_task.reset();
        }
        if (_name_owner_chaged_task != nullptr) {
            _name_owner_chaged_task->resume({}) >> JINX_IGNORE_RESULT;
            _name_owner_chaged_task.reset();
        }
        if (_sleep_listener_task != nullptr) {
            _sleep_listener_task->resume({}) >> JINX_IGNORE_RESULT;
            _sleep_listener_task.reset();
        }
        _verify_finished.reset();
        AsyncDBusObject::async_finalize();
    }

    Async get_uid() {
        auto& msg = get_message();
        const auto* sender = dbus_message_get_sender(msg);
        AsyncDBusMessage GetConnectionUnixUser{
            dbus_message_new_method_call(
                "org.freedesktop.DBus", 
                "/org/freedesktop/DBus", 
                "org.freedesktop.DBus", 
                "GetConnectionUnixUser")
        };

        DBusMessageIter args{};
        dbus_message_iter_init_append(GetConnectionUnixUser, &args);
        dbus_message_iter_append_basic(&args, DBUS_TYPE_STRING, &sender);

        return *this 
            / _send_with_reply(_connection, GetConnectionUnixUser, std::chrono::seconds(5)) 
            / &WorkerDevice::check_uid;
    }

    Async check_uid() {
        auto& unix_user = _send_with_reply.get_result();
        if (dbus_message_get_type(unix_user) == DBUS_MESSAGE_TYPE_ERROR) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.Internal", "get sender uid failed")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }

        // get uid
        dbus_uint32_t uid = UINT32_MAX;

        DBusMessageIter result{};
        if (dbus_message_iter_init(unix_user, &result) == FALSE or dbus_message_iter_get_arg_type(&result) != DBUS_TYPE_UINT32) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.Internal", "get sender uid failed")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }
        dbus_message_iter_get_basic(&result, &uid);

        // get username
        DBusMessageIter args{};
        dbus_message_iter_init(get_message(), &args);
        if (dbus_message_iter_get_arg_type(&args) != DBUS_TYPE_STRING) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), DBUS_ERROR_INVALID_ARGS, "missing username")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }
        const char* username = nullptr;
        dbus_message_iter_get_basic(&args, &username);

        const auto* pwd = getpwuid(uid);

        if (pwd == nullptr) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.Internal", "get peer uid failed")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }

        if (username == nullptr or username[0] == 0) {
            username = pwd->pw_name;
        }

        if (strcmp(pwd->pw_name, username) != 0 and uid != 0) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.PermissionDenied", "permission denied")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }

        dbus_message_set_data(get_message(), MessageData::get_slot(), new MessageData{username}, MessageData::release);

        return AsyncDBusObject::handle_message();
    }

    Async check_sender() {
        auto& msg = get_message();

        if (not _claimed) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.ClaimDevice", "not claimed")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }

        // get sender
        const char* sender = dbus_message_get_sender(msg);

        if (_claimed_sender != sender) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.PermissionDenied", "this device claimed by another sender")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }

        return AsyncDBusObject::handle_message();
    }

    Async handle_message() override {
        auto& msg = get_message();
        const auto* method = dbus_message_get_member(msg);
        const char* sender = dbus_message_get_sender(msg);

        using namespace jinx::hash;
        auto method_key = hash_string(method);

        switch(method_key) {
            case "ListEnrolledFingers"_hash:
            case "DeleteEnrolledFingers"_hash:
            case "Claim"_hash:
                return get_uid();
            case "EnrollStop"_hash:
            case "EnrollStart"_hash:
            case "VerifyStop"_hash:
            case "VerifyStart"_hash:
            case "DeleteEnrolledFinger"_hash:
            case "DeleteEnrolledFingers2"_hash:
            case "Release"_hash:
                return check_sender();
            default: break;
        }
        return AsyncDBusObject::handle_message();
    }
    
    Async list_enrolled_fingers() {
        auto& msg = get_message();
        
        // get username
        auto* data = MessageData::get_data(msg);

        // reply
        AsyncDBusMessage reply{
            dbus_message_new_method_return(msg)
        };

        size_t num_enrolled = _storage->get_enrolled_count(data->_username);
        if (num_enrolled == 0) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.NoEnrolledPrints", "NoEnrolledPrints")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }
        DBusMessageIter args{};
        DBusMessageIter array{};
        dbus_message_iter_init_append(reply, &args);
        dbus_message_iter_open_container(&args, DBUS_TYPE_ARRAY, "s", &array);
        _storage->foreach(data->_username, [&](Fingerprint& print){
            const char* name = print._name.c_str();
            dbus_message_iter_append_basic(&array, DBUS_TYPE_STRING, &name);
            return false;
        });
        dbus_message_iter_close_container(&args, &array);
        return *this / _send_message(_connection, reply) / &WorkerDevice::run;
    }

    Async delete_enrolled_fingers() {
        auto& msg = get_message();
        
        // get username
        auto* data = MessageData::get_data(msg);

        _storage->delete_all(data->_username);
        _storage->save();
        
        AsyncDBusMessage reply{
            dbus_message_new_method_return(msg)
        };
        return *this / _send_message(_connection, reply) / &WorkerDevice::run;
    }

    Async delete_enrolled_fingers2() {
        auto& msg = get_message();

        _storage->delete_all(_claimed_user);
        _storage->save();
        
        AsyncDBusMessage reply{
            dbus_message_new_method_return(msg)
        };
        return *this / _send_message(_connection, reply) / &WorkerDevice::run;
    }

    Async delete_enrolled_finger() {
        auto& msg = get_message();

        // get name
        DBusMessageIter args{};
    
        if (dbus_message_iter_init(get_message(), &args) == FALSE or dbus_message_iter_get_arg_type(&args) != DBUS_TYPE_STRING) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), DBUS_ERROR_INVALID_ARGS, "invalid argument")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }
        const char* name = nullptr;
        dbus_message_iter_get_basic(&args, &name);

        if (not _storage->delete_fingerprint(_claimed_user, name)) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.InvalidFingername", "invalid finger name")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }
        _storage->save();
        
        AsyncDBusMessage reply{
            dbus_message_new_method_return(msg)
        };
        return *this / _send_message(_connection, reply) / &WorkerDevice::run;
    }

    Async name_owner_changed() {
        auto& msg = get_message();
        DBusMessageIter args{};

        const char* name = nullptr;
        const char* old_owner = nullptr;
        const char* new_owner = nullptr;

        if (dbus_message_iter_init(msg, &args) == FALSE or dbus_message_iter_get_arg_type(&args) != DBUS_TYPE_STRING) {
            return run();
        }

        dbus_message_iter_get_basic(&args, &name);

        if (dbus_message_iter_next(&args) == FALSE or dbus_message_iter_get_arg_type(&args) != DBUS_TYPE_STRING) {
            return run();
        }

        dbus_message_iter_get_basic(&args, &old_owner);

        if (dbus_message_iter_next(&args) == FALSE or dbus_message_iter_get_arg_type(&args) != DBUS_TYPE_STRING) {
            return run();
        }

        dbus_message_iter_get_basic(&args, &new_owner);

        cleanup_finished_verify();

        // Filter: only process NameOwnerChanged for our claimed sender's bus name
        if (_claimed_sender.empty()) {
            return run();
        }

        // The 'name' argument is the unique bus name (e.g., ":1.2010")
        if (name != _claimed_sender) {
            return run();
        }

        if (new_owner[0] == 0) {
            // D-Bus name was released - client (gnome-shell) disconnected
            // When verify completes successfully (verify-match),
            // gnome-shell releases its bus name before switching to login screen.
            // The task is finishing its cleanup (stop() -> FPP_StopSensor).
            // We must NOT interfere with this cleanup - just let it complete.
            if (_enroll_verify_task != nullptr) {
                _release_claim_pending = true;
                return *this
                    / _put_image(_image_queue, FPCEvent{FPCEvent::FPP_EnrollVerifyStop, {}, {}})
                    / &WorkerDevice::run;
            } else {
                // No active task - safe to clean up state
                clear_claim();
            }
            return run();
        }

        // new_owner is non-empty - client re-acquired the name
        return run();
    }

    Async prepare_for_sleep() {
        auto& msg = get_message();
        DBusMessageIter args{};
        dbus_bool_t suspending = FALSE;
        if (dbus_message_iter_init(msg, &args) == FALSE
            or dbus_message_iter_get_arg_type(&args) != DBUS_TYPE_BOOLEAN)
        {
            return run();
        }
        dbus_message_iter_get_basic(&args, &suspending);

        if (suspending == FALSE) {
            syslog(LOG_AUTH | LOG_INFO, "system resume: sensor ready");
            return run();
        }

        syslog(LOG_AUTH | LOG_INFO, "system suspend: stopping sensor");
        cleanup_finished_verify();
        if (_enroll_verify_task != nullptr) {
            async_cancel(_enroll_verify_task) >> JINX_IGNORE_RESULT;
            _enroll_verify_task.reset();
        }
        _verify_finished.reset();
        _device_state._finger_present = false;
        _device_state._finger_needed = true;
        return *this
            / _put_image(_event_queue, FPCEvent{FPCEvent::FPP_StopSensor, {}, {}})
            / &WorkerDevice::run;
    }

    Async claim() {
        auto& msg = get_message();
        cleanup_finished_verify();

        if (_claimed) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.AlreadyInUse", "device already claimed")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }

        // get username
        auto* data = MessageData::get_data(msg);

        // get sender
        const char* sender = dbus_message_get_sender(msg);

        // add match
        std::string rule{"type='signal', interface='org.freedesktop.DBus', member='NameOwnerChanged', arg0='"};
        rule.append(sender);
        rule.append("'");

        _name_owner_chaged_task = task_new<WorkerListen>(
            _connection,
            get_message_queue(),
            rule,
            "org.freedesktop.DBus",
            "NameOwnerChanged");

        _claimed = true;
        _claimed_sender = sender;
        _claimed_user = data->_username;

        AsyncDBusMessage reply{
            dbus_message_new_method_return(msg)
        };
        return *this / _send_message(_connection, reply) / &WorkerDevice::run;
    }

    Async release() {
        auto& msg = get_message();

        cleanup_finished_verify();

        if (_name_owner_chaged_task != nullptr) {
            _name_owner_chaged_task->resume({}) >> JINX_IGNORE_RESULT;
            _name_owner_chaged_task.reset();
        }

        if (_enroll_verify_task != nullptr) {
            async_cancel(_enroll_verify_task) >> JINX_IGNORE_RESULT;
            _enroll_verify_task.reset();
        }

        _claimed = false;
        _claimed_sender.clear();
        _claimed_user.clear();
        _release_claim_pending = false;
        _verify_finished.reset();

        AsyncDBusMessage reply{
            dbus_message_new_method_return(msg)
        };
        return *this
            / _send_message(_connection, reply)
            / &WorkerDevice::stop_sensor_after_release;
    }

    Async stop_sensor_after_release() {
        return *this
            / _put_image(_event_queue, FPCEvent{FPCEvent::FPP_StopSensor, {}, {}})
            / &WorkerDevice::run;
    }

    Async enroll_verify_start() {
        cleanup_finished_verify();
        const char* method = dbus_message_get_member(get_message());
        bool is_verify = strcmp(method, "VerifyStart") == 0;

        if (_enroll_verify_task != nullptr) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.AlreadyInUse", "device already in use")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }

        // get finger name
        DBusMessageIter args{};
        if (dbus_message_iter_init(get_message(), &args) == FALSE or dbus_message_iter_get_arg_type(&args) != DBUS_TYPE_STRING) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), DBUS_ERROR_INVALID_ARGS, "invalid argument")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }
        const char* finger_name = nullptr;
        dbus_message_iter_get_basic(&args, &finger_name);

        // std::cout << finger_name << std::endl;

        bool exists = _storage->check(_claimed_user, finger_name);
        // if (not is_verify and exists) {
        //     AsyncDBusMessage reply{
        //         dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.InvalidFingername", "already enrolled")
        //     };
        //     return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        // }
        if (is_verify and not Fingerprint::is_any(finger_name) and not exists) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.NoEnrolledPrints", "NoEnrolledPrints")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }

        _verify_finished = std::make_shared<bool>(false);
        auto verify_finished = _verify_finished;
        _enroll_verify_task = task_new<WorkerEnrollVerify>(
            _manager, 
            &_device_state, 
            _event_queue, 
            _image_queue,
            _claimed_user, 
            finger_name, 
            _dbus_path, 
            _storage,
            is_verify,
            [verify_finished]() { *verify_finished = true; });

        AsyncDBusMessage reply{
            dbus_message_new_method_return(get_message())
        };
        return *this / _send_message(_connection, reply) / &WorkerDevice::run;
    }

    Async enroll_verify_stop() {
        if (_enroll_verify_task == nullptr) {
            AsyncDBusMessage reply{
                dbus_message_new_error(get_message(), "net.reactivated.Fprint.Error.NoActionInProgress", "invalid state")
            };
            return *this / _send_message(_connection, reply) / &WorkerDevice::run;
        }

        AsyncDBusMessage reply{
            dbus_message_new_method_return(get_message())
        };
        return *this / _send_message(_connection, reply) / &WorkerDevice::send_enroll_stop;
    }

    Async send_enroll_stop() {
        if (_enroll_verify_task != nullptr) {
            async_cancel(_enroll_verify_task) >> JINX_IGNORE_RESULT;
            _enroll_verify_task.reset();
        }
        _verify_finished.reset();
        // There may be no active WorkerEnrollVerify anymore to translate
        // FPP_EnrollVerifyStop into FPP_StopSensor, so stop the sensor directly.
        return *this / _put_image(_event_queue, FPCEvent{FPCEvent::FPP_StopSensor, {}, {}}) / &WorkerDevice::run;
    }

    // TODO signal PropertiesChanged

    Async handle_get_property() override {
        auto& msg = get_message();
        AsyncDBusMessage reply{};
        char* intarface{nullptr};

        DBusMessageIter args{};
        if (dbus_message_iter_init(msg, &args) == FALSE or dbus_message_iter_get_arg_type(&args) != DBUS_TYPE_STRING) {
            reply.reset(dbus_message_new_error_printf(msg, DBUS_ERROR_INVALID_ARGS, "invalid argument"));
        } else {
            dbus_message_iter_get_basic(&args, &intarface);

            const char* name = nullptr;
            dbus_message_iter_next(&args);
            if (dbus_message_iter_get_arg_type(&args) != DBUS_TYPE_STRING) {
                reply.reset(dbus_message_new_error_printf(msg, DBUS_ERROR_INVALID_ARGS, "invalid argument"));
                return *this / _send_message(_connection, reply) / &WorkerDevice::run;
            }
            dbus_message_iter_get_basic(&args, &name);

            using namespace hash;

            auto name_key = hash_string(name);
            switch(name_key) {
                case "name"_hash:
                {
                    DBusMessageIter result{};
                    DBusMessageIter variant{};
                    const char* device_name = _device_name.c_str();

                    reply.reset(dbus_message_new_method_return(msg));
                    dbus_message_iter_init_append(reply, &result);
                    dbus_message_iter_open_container(&result, DBUS_TYPE_VARIANT, "s", &variant);
                    dbus_message_iter_append_basic(&variant, DBUS_TYPE_STRING, &device_name);
                    dbus_message_iter_close_container(&result, &variant);
                }
                    break;
                case "num-enroll-stages"_hash:
                {
                    DBusMessageIter result{};
                    DBusMessageIter variant{};

                    reply.reset(dbus_message_new_method_return(msg));
                    dbus_message_iter_init_append(reply, &result);
                    dbus_message_iter_open_container(&result, DBUS_TYPE_VARIANT, "i", &variant);
                    dbus_message_iter_append_basic(&variant, DBUS_TYPE_INT32, &_num_enroll_stages);
                    dbus_message_iter_close_container(&result, &variant);
                }
                    break;
                case "scan-type"_hash:
                {
                    DBusMessageIter result{};
                    DBusMessageIter variant{};
                    const char* scan_type = _scan_type.c_str();

                    reply.reset(dbus_message_new_method_return(msg));
                    dbus_message_iter_init_append(reply, &result);
                    dbus_message_iter_open_container(&result, DBUS_TYPE_VARIANT, "s", &variant);
                    dbus_message_iter_append_basic(&variant, DBUS_TYPE_STRING, &scan_type);
                    dbus_message_iter_close_container(&result, &variant);
                }
                    break;
                case "finger-present"_hash:
                {
                    DBusMessageIter result{};
                    DBusMessageIter variant{};
                    dbus_bool_t present = _device_state._finger_present ? TRUE : FALSE;

                    reply.reset(dbus_message_new_method_return(msg));
                    dbus_message_iter_init_append(reply, &result);
                    dbus_message_iter_open_container(&result, DBUS_TYPE_VARIANT, "b", &variant);
                    dbus_message_iter_append_basic(&variant, DBUS_TYPE_BOOLEAN, &present);
                    dbus_message_iter_close_container(&result, &variant);
                }
                    break;
                case "finger-needed"_hash:
                {
                    DBusMessageIter result{};
                    DBusMessageIter variant{};
                    dbus_bool_t needed = _device_state._finger_needed ? TRUE : FALSE;

                    reply.reset(dbus_message_new_method_return(msg));
                    dbus_message_iter_init_append(reply, &result);
                    dbus_message_iter_open_container(&result, DBUS_TYPE_VARIANT, "b", &variant);
                    dbus_message_iter_append_basic(&variant, DBUS_TYPE_BOOLEAN, &needed);
                    dbus_message_iter_close_container(&result, &variant);
                }
                    break;
                default:
                    reply.reset(dbus_message_new_error_printf(msg, DBUS_ERROR_UNKNOWN_PROPERTY, "no such property"));
            }
        }
        return *this / _send_message(_connection, reply) / &WorkerDevice::run;
    }

    Async handle_get_all_properties() override {
        auto& msg = get_message();
        AsyncDBusMessage reply(
            dbus_message_new_method_return(msg)
        );
        const char* name = nullptr;
        const char* string_value = nullptr;
        dbus_bool_t bool_value = FALSE;

        DBusMessageIter iter{};
        dbus_message_iter_init_append(reply, &iter);
        
        DBusMessageIter sub{};
        dbus_message_iter_open_container(&iter, DBUS_TYPE_ARRAY, "{sv}", &sub);
        
        DBusMessageIter keyvalue{};
        DBusMessageIter value{};

        dbus_message_iter_open_container(&sub, DBUS_TYPE_DICT_ENTRY, nullptr, &keyvalue);
        name = "name";
        string_value = _device_name.c_str();
        dbus_message_iter_append_basic(&keyvalue, DBUS_TYPE_STRING, &name);
        dbus_message_iter_open_container(&keyvalue, DBUS_TYPE_VARIANT, "s", &value);
        dbus_message_iter_append_basic(&value, DBUS_TYPE_STRING, &string_value);
        dbus_message_iter_close_container(&keyvalue, &value);
        dbus_message_iter_close_container(&sub, &keyvalue);

        dbus_message_iter_open_container(&sub, DBUS_TYPE_DICT_ENTRY, nullptr, &keyvalue);
        name = "num-enroll-stages";
        dbus_message_iter_append_basic(&keyvalue, DBUS_TYPE_STRING, &name);
        dbus_message_iter_open_container(&keyvalue, DBUS_TYPE_VARIANT, "i", &value);
        dbus_message_iter_append_basic(&value, DBUS_TYPE_INT32, &_num_enroll_stages);
        dbus_message_iter_close_container(&keyvalue, &value);
        dbus_message_iter_close_container(&sub, &keyvalue);

        dbus_message_iter_open_container(&sub, DBUS_TYPE_DICT_ENTRY, nullptr, &keyvalue);
        name = "scan-type";
        string_value = _scan_type.c_str();
        dbus_message_iter_append_basic(&keyvalue, DBUS_TYPE_STRING, &name);
        dbus_message_iter_open_container(&keyvalue, DBUS_TYPE_VARIANT, "s", &value);
        dbus_message_iter_append_basic(&value, DBUS_TYPE_STRING, &string_value);
        dbus_message_iter_close_container(&keyvalue, &value);
        dbus_message_iter_close_container(&sub, &keyvalue);

        dbus_message_iter_open_container(&sub, DBUS_TYPE_DICT_ENTRY, nullptr, &keyvalue);
        name = "finger-present";
        bool_value = _device_state._finger_present ? TRUE : FALSE;
        dbus_message_iter_append_basic(&keyvalue, DBUS_TYPE_STRING, &name);
        dbus_message_iter_open_container(&keyvalue, DBUS_TYPE_VARIANT, "b", &value);
        dbus_message_iter_append_basic(&value, DBUS_TYPE_BOOLEAN, &bool_value);
        dbus_message_iter_close_container(&keyvalue, &value);
        dbus_message_iter_close_container(&sub, &keyvalue);

        dbus_message_iter_open_container(&sub, DBUS_TYPE_DICT_ENTRY, nullptr, &keyvalue);
        name = "finger-needed";
        bool_value = _device_state._finger_needed ? TRUE : FALSE;
        dbus_message_iter_append_basic(&keyvalue, DBUS_TYPE_STRING, &name);
        dbus_message_iter_open_container(&keyvalue, DBUS_TYPE_VARIANT, "b", &value);
        dbus_message_iter_append_basic(&value, DBUS_TYPE_BOOLEAN, &bool_value);
        dbus_message_iter_close_container(&keyvalue, &value);
        dbus_message_iter_close_container(&sub, &keyvalue);

        dbus_message_iter_close_container(&iter, &sub);
        return *this / _send_message(_connection, reply) / &WorkerDevice::run;
    }
};

class TLSEventReader : public AsyncRoutine {
    BIOPipePtr _pipe{};
    Queue<std::queue<FPCEvent>>* _event_queue{nullptr};

    enum {
        ModeInitial,
        ModeRecv,
    } _mode{ModeInitial};

    size_t _received_length{0};
    size_t _event_length{0};
    std::vector<FPCBuffer> _buffers;
    FPCBuffer _buffer{};

    Queue<std::queue<FPCEvent>>::Put _put_event{};

public:
    TLSEventReader& operator ()(BIOPipePtr& pipe, Queue<std::queue<FPCEvent>>* queue) {
        _pipe = pipe;
        _event_queue = queue;
        async_start(&TLSEventReader::accept);
        return *this;
    }

    Async handle_error(const error::Error& error) override {
        auto state = AsyncRoutine::handle_error(error);
        if (state != ControlState::Raise) {
            return state;
        }

        _buffers.clear();
        _buffer.reset();
        fatal_restart("TLS reader error", error);
    }

    void async_finalize() noexcept override {
        _put_event.reset();
        _buffers.clear();
        AsyncRoutine::async_finalize();
    }

    Async accept() {
        return *this / _pipe->_ssl_server.accept() / &TLSEventReader::ready;
    }

    Async ready() {
        return *this / _put_event(_event_queue, FPCEvent{ FPCEvent::TLS_Ready, {} }) / &TLSEventReader::read;
    }

    Async read() {
        _buffer = _pipe->_allocator.allocate(FPCBufferConfig{});
        if (_buffer == nullptr) {
            error::fatal("out of memory");
        }
        return *this / _pipe->_ssl_server.read(&_buffer.get()->view()) / &TLSEventReader::process;
    }

    Async process() {
        _received_length += _buffer->size();
        _buffers.emplace_back(std::move(_buffer));

        if (_mode == ModeInitial) {
            auto& front = _buffers.front();
            assert(front->capacity() > sizeof(fpc_event));

            auto buf = front->slice_for_consumer();
            if (buf._size < sizeof(fpc_event)) {
                syslog(LOG_AUTH | LOG_ERR, "invalid TLS event data length");
                _event_queue->reset();
                return async_return();
            }

            const auto* event = reinterpret_cast<const fpc_event*>(buf.data());
            _event_length = ntohl(event->len);
            _mode = ModeRecv;
        }
        
        if (_mode == ModeRecv) {
            if (_received_length < _event_length) {
                return read();
            }
        }

        assert(_received_length == _event_length);
        _received_length = 0;
        _mode = ModeInitial;
        {
            auto& front = _buffers.front();
            auto buf = front->slice_for_consumer();
            front->consume(sizeof(fpc_event)).abort_on(Failed_, "buffer overflow");
            assert(buf._size >= sizeof(fpc_event));
            auto event = *reinterpret_cast<const fpc_event*>(buf.data());
            event.code = ntohl(event.code);
            event.len = ntohl(event.len);
            auto buffers = std::move(_buffers);
            _buffers.clear();
            return *this
                / _put_event(_event_queue, FPCEvent{FPCEvent::FPC_Event, event, std::move(buffers)})
                / &TLSEventReader::read;
        }
    }
};

// Read data from USB device
class USBInput : public AsyncRoutine {
    libusb_device_handle* _handle{};
    libusb_endpoint_descriptor _endpoint{};
    libusb_transfer* _transfer{};
    BIOPipePtr _pipe;
    Queue<std::queue<FPCEvent>>* _event_queue{nullptr};

    enum {
        ModeInitial,
        ModeRecv,
    } _mode{ModeInitial};

    size_t _received_length{0};
    size_t _event_length{0};
    std::vector<FPCBuffer> _buffers;
    size_t _buffer_index{};

    jinx::usb::USBBulkTransfer _bulk_transfer{};
    Queue<std::queue<FPCEvent>>::Put _put_event{};

public:
    USBInput& operator ()(
        libusb_device_handle* handle, 
        libusb_endpoint_descriptor& endpoint, 
        BIOPipePtr& pipe,
        Queue<std::queue<FPCEvent>>* queue) 
    {
        _handle = handle;
        _endpoint = endpoint;
        _pipe = pipe;
        _event_queue = queue;
        if (_transfer == nullptr) {
            _transfer = libusb_alloc_transfer(0);
        }
        async_start(&USBInput::prepare);
        return *this;
    }

    USBInput() = default;

    ~USBInput() override {
        if (_transfer != nullptr) {
            libusb_free_transfer(_transfer);
            _transfer = nullptr;
        }
    }

    JINX_NO_COPY_NO_MOVE(USBInput);

protected:
    void async_finalize() noexcept override {
        _put_event.reset();
        _pipe.reset();
        _buffers = {};
        AsyncRoutine::async_finalize();
    }

    Async handle_error(const error::Error& error) override {
        auto state = AsyncRoutine::handle_error(error);
        if (state != ControlState::Raise) {
            return state;
        }

        fatal_restart("USB input error", error);
    }

    Async prepare() {
        auto buf = _pipe->_allocator.allocate(FPCBufferConfig{});
        if (buf == nullptr) {
            error::fatal("out of memory");
        }
        _buffers.emplace_back(std::move(buf));
        return recv();
    }

    Async recv() {
        assert(not _buffers.empty());
        auto& buffer = _buffers.back();
        auto iobuf = buffer->slice_for_producer();
        if (iobuf._size == 0) {
            return prepare();
        }
        return *this 
            / _bulk_transfer(_handle, _endpoint.bEndpointAddress, iobuf, std::chrono::seconds(0)) 
            / &USBInput::parse;
    }

    Async parse() {
        auto ret = _bulk_transfer.get_result();
        _received_length += ret;

        {
            auto& back = _buffers.back();
            back->commit(ret).abort_on(Failed_, "buffer overflow");
        }

        if (_mode == ModeInitial) {
            auto& front = _buffers.front();
            assert(front->capacity() > sizeof(fpc_event));

            auto buf = front->slice_for_consumer();
            if (buf._size < sizeof(fpc_event)) {
                return recv();
            }

            const auto* event = reinterpret_cast<const fpc_event*>(buf.data());
            _event_length = ntohl(event->len);
            _mode = ModeRecv;
        }
        
        if (_mode == ModeRecv) {
            if (_received_length < _event_length) {
                return recv();
            }
        }

        assert(_received_length == _event_length);
        _received_length = 0;
        _mode = ModeInitial;
        {
            auto& front = _buffers.front();
            auto buf = front->slice_for_consumer();
            front->consume(sizeof(fpc_event)).abort_on(Failed_, "buffer overflow");
            assert(buf._size >= sizeof(fpc_event));
            auto event = *reinterpret_cast<const fpc_event*>(buf.data());
            event.code = ntohl(event.code);
            event.len = ntohl(event.len);
            if (event.code == ev_tls) {
                _buffer_index = 0;
                return handle_tls_data();
            }
            auto buffers = std::move(_buffers);
            _buffers.clear();
            return *this 
                / _put_event(_event_queue, FPCEvent{FPCEvent::FPC_Event, event, std::move(buffers)}) 
                / &USBInput::prepare;
        }
    }

    Async handle_tls_data() {
        if (_buffer_index >= _buffers.size()) {
            _buffers.clear();
            return prepare();
        }
        auto& buffer = _buffers.at(_buffer_index);
        ++ _buffer_index;
        return *this / _pipe->_bio_server.write(&buffer.get()->view()) / &USBInput::handle_tls_data;
    }
};

// Write data into USB device
class USBOutput : public AsyncRoutine {
    libusb_device_handle* _handle{};
    libusb_endpoint_descriptor _endpoint;
    BIOPipePtr _pipe{};
    
    HeapBuffer _buffer{};
    buffer::BufferView _payload{};

    jinx::usb::USBControlTransfer _control_transfer{};

public:
    USBOutput& operator ()(
        libusb_device_handle* handle, 
        libusb_endpoint_descriptor& endpoint, 
        BIOPipePtr& pipe) 
    {
        _handle = handle;
        _endpoint = endpoint;
        _pipe = pipe;

        auto size = LIBUSB_CONTROL_SETUP_SIZE + _endpoint.wMaxPacketSize;
        _buffer = HeapBuffer{
            (unsigned char*)malloc(size)}; // NOLINT
        _payload = {_buffer.get() + LIBUSB_CONTROL_SETUP_SIZE, _endpoint.wMaxPacketSize, 0, 0};
        async_start(&USBOutput::read_bio_stream);
        return *this;
    }

protected:
    void async_finalize() noexcept override {
        _pipe.reset();
        _buffer.reset();
        AsyncRoutine::async_finalize();
    }

    Async handle_error(const error::Error& error) override {
        auto state = AsyncRoutine::handle_error(error);
        if (state != ControlState::Raise) {
            return state;
        }

        fatal_restart("USB output error", error);
    }

    Async read_bio_stream() {
        return *this / _pipe->_bio_server.read(&_payload) / &USBOutput::send;
    }

    Async send() {
        if (_payload.size() == 0) {
            _payload.reset_empty();
            return read_bio_stream();
        }

        auto size = std::min(_payload.size(), (size_t)_endpoint.wMaxPacketSize);

        libusb_fill_control_setup(
            _buffer, 
            CTRL_HOST_TO_DEVICE, 
            cmd_tls_data, 
            0x0001, 0, size);
        _payload.consume(size) >> JINX_IGNORE_RESULT;
        return *this / _control_transfer(_handle, _buffer.get(), std::chrono::seconds(10)) / &USBOutput::send;
    }
};

// Retry opening the sensor if the initial open fails transiently.
class RetryTask : public AsyncRoutine {
    fingerpp::Manager* _manager{};
    fingerpp::USBDeviceInfo* _info{};
    async::Sleep _sleep{};
    int _attempts_left{0};

public:
    RetryTask& operator ()(
        fingerpp::Manager* manager,
        fingerpp::USBDeviceInfo* info,
        std::chrono::milliseconds delay,
        int attempts)
    {
        _manager = manager;
        _info = info;
        _attempts_left = attempts;
        _sleep(delay);
        async_start(&RetryTask::wait);
        return *this;
    }

protected:
    Async handle_error(const error::Error&) override {
        return async_return();
    }

    static libusb_device* find_device(fingerpp::Manager* manager, uint16_t vendor, uint16_t product) {
        libusb_device** list = nullptr;
        auto count = libusb_get_device_list(static_cast<libusb_context*>(manager->get_usb()), &list);
        if (count < 0 or list == nullptr) {
            return nullptr;
        }

        libusb_device* found = nullptr;
        for (ssize_t index = 0; index < count; ++index) {
            libusb_device_descriptor desc{};
            if (libusb_get_device_descriptor(list[index], &desc) == 0
                and desc.idVendor == vendor
                and desc.idProduct == product)
            {
                found = libusb_ref_device(list[index]);
                break;
            }
        }
        libusb_free_device_list(list, 1);
        return found;
    }

    Async wait() {
        return *this / _sleep / &RetryTask::retry;
    }

    Async retry() {
        if (_info == nullptr or _info->_attached) {
            return async_return();
        }

        auto* device = find_device(_manager, _info->_vendor, _info->_product);
        if (device == nullptr) {
            --_attempts_left;
            syslog(LOG_AUTH | LOG_WARNING, "sensor reopen failed: device not found, attempts left: %d",
                   _attempts_left);
            if (_attempts_left > 0) {
                _sleep(std::chrono::milliseconds(3000));
                return *this / _sleep / &RetryTask::retry;
            }
            return async_return();
        }

        USBDeviceHandle handle{};
        int ret = libusb_open(device, handle.address());
        libusb_unref_device(device);
        if (ret == 0 and handle != nullptr) {
            syslog(LOG_AUTH | LOG_INFO, "retrying sensor initialization");
            start(_manager, _info, std::move(handle));
            return async_return();
        }

        --_attempts_left;
        syslog(LOG_AUTH | LOG_WARNING, "sensor reopen failed: %s, attempts left: %d",
               libusb_error_name(ret), _attempts_left);
        if (_attempts_left > 0) {
            _sleep(std::chrono::milliseconds(3000));
            return *this / _sleep / &RetryTask::retry;
        }
        return async_return();
    }
};

// Exit if the TLS session/device does not become ready in time so systemd
// restarts the daemon instead of leaving it alive without a device.
class StartupWatchdog : public AsyncRoutine {
    Queue<std::queue<FPCEvent>>* _event_queue{};
    const bool* _ready{};
    async::Sleep _sleep{};

public:
    StartupWatchdog& operator ()(
        Queue<std::queue<FPCEvent>>* event_queue,
        const bool* ready,
        std::chrono::milliseconds timeout)
    {
        _event_queue = event_queue;
        _ready = ready;
        _sleep(timeout);
        async_start(&StartupWatchdog::wait);
        return *this;
    }

protected:
    Async handle_error(const error::Error&) override {
        return async_return();
    }

    Async wait() {
        return *this / _sleep / &StartupWatchdog::check;
    }

    Async check() {
        if (_ready != nullptr and not *_ready) {
            syslog(LOG_AUTH | LOG_ERR, "sensor startup timeout, exiting for clean restart");
            _exit(1);
        }
        return async_return();
    }
};

class WorkerControl : public AsyncRoutine 
{
    fingerpp::Manager* _manager{};
    fingerpp::USBDeviceInfo* _device_info{};
    USBDeviceHandle _handle;
    libusb_interface_descriptor _interface{};
    libusb_endpoint_descriptor _endpoint;

    std::vector<unsigned char> _tls_key{};
    BIOPipePtr _pipe;
    Queue<std::queue<FPCEvent>> _event_queue{0};
    Queue<std::queue<FPCEvent>> _image_queue{0};
    unsigned char _control_buffer[LIBUSB_CONTROL_SETUP_SIZE + 1000];
    std::vector<TaskPtr> _tasks{};
    bool _ready{};
    bool _interface_claimed{};
    TaskPtr _device_task{};
    FingerprintStorage _storage{};
    std::string device_unique_id{};

    Queue<std::queue<FPCEvent>>::Get _get_event{};
    Queue<std::queue<FPCEvent>>::Put _put_image{};
    jinx::usb::USBControlTransfer _control_transfer{};
    async::Sleep _sleep{};

public:
    WorkerControl& operator ()(
        fingerpp::Manager* manager,
        fingerpp::USBDeviceInfo* info,
        USBDeviceHandle&& handle) 
    {
        _manager = manager;
        _device_info = info;
        _handle = std::move(handle);
        _ready = false;
        _interface_claimed = false;
        _device_info->_attached = true;
        async_start(&WorkerControl::init);
        return *this;
    }

protected:
    static bool find_endpoint(libusb_device* dev, libusb_interface_descriptor* interface, libusb_endpoint_descriptor* endpoint) 
    {
        struct libusb_config_descriptor* config_desc{};
        int ret = libusb_get_active_config_descriptor(dev, &config_desc);
        if (ret < 0 or config_desc == nullptr) {
            return false;
        }

        bool found = false;
        for (int intf_idx = 0 ; intf_idx < config_desc->bNumInterfaces and not found; ++intf_idx) {
            const struct libusb_interface* iface = &config_desc->interface[intf_idx];
            for (int intf_desc_idx = 0 ; intf_desc_idx < iface->num_altsetting and not found; ++intf_desc_idx) {
                const struct libusb_interface_descriptor* iface_desc = &iface->altsetting[intf_desc_idx];
                for (int endp_idx = 0 ; endp_idx < iface_desc->bNumEndpoints; ++endp_idx) {
                    const struct libusb_endpoint_descriptor* endp_desc = &iface_desc->endpoint[endp_idx];
                    if (endp_desc->bEndpointAddress == 0x82) {
                        *interface = *iface_desc;
                        *endpoint = *endp_desc;
                        found = true;
                        break;
                    }
                }
            }
        }
        libusb_free_config_descriptor(config_desc);
        return found;
    }

    void async_finalize() noexcept override {
        _get_event.reset();
        _put_image.reset();
        _event_queue.reset();
        _image_queue.reset();

        if (_device_info != nullptr) {
            _device_info->_attached = false;
        }

        if (_device_task != nullptr) {
            async_cancel(_device_task) >> JINX_IGNORE_RESULT;
            _device_task.reset();
        }

        for (auto& task : _tasks) {
            async_cancel(task) >> JINX_IGNORE_RESULT;
        }
        _tasks.clear();
        
        std::fill(_tls_key.begin(), _tls_key.end(), 0);
        _tls_key.clear();

        if (_handle != nullptr and _interface_claimed) {
            libusb_release_interface(_handle, _interface.bInterfaceNumber);
            _interface_claimed = false;
        }
        _handle.reset();
        _pipe.reset();

        AsyncRoutine::async_finalize();
    }

    Async handle_error(const error::Error& error) override {
        auto state = AsyncRoutine::handle_error(error);
        if (state != ControlState::Raise) {
            return state;
        }

        if (error.category() == category_transfer()
            and static_cast<libusb_transfer_status>(error.value()) == LIBUSB_TRANSFER_STALL
            and _handle != nullptr)
        {
            libusb_clear_halt(_handle, _endpoint.bEndpointAddress);
        }

        fatal_restart("device worker error", error);
    }

    Async init() {
        auto ret = find_endpoint(libusb_get_device(_handle), &_interface, &_endpoint);
        if (not ret) {
            syslog(LOG_AUTH | LOG_ERR, "sensor endpoint not found");
            jinx_log_error() << "endpoint not found\n";
            return async_throw(make_error(LIBUSB_ERROR_NOT_FOUND));
        }

        int claim_ret = libusb_claim_interface(_handle, _interface.bInterfaceNumber);
        if (claim_ret != 0) {
            syslog(LOG_AUTH | LOG_ERR, "unable to claim USB interface: %s",
                   libusb_error_name(claim_ret));
            jinx_log_error() << "unable to claim USB interface: "
                             << libusb_error_name(static_cast<libusb_error>(claim_ret)) << std::endl;
            return async_throw(make_error(static_cast<libusb_error>(claim_ret)));
        }
        _interface_claimed = true;

        // TODO cmd_get_unique_id
        device_unique_id = "fpc9201";

        return indicate_s_state();
    }

    Async indicate_s_state() {
        libusb_fill_control_setup( _control_buffer, CTRL_HOST_TO_DEVICE, cmd_indicate_s_state, 0x0010, 0x0000, 0);
        return *this 
            / _control_transfer(_handle, _control_buffer, std::chrono::seconds(10)) 
            / &WorkerControl::get_state;
    }

    Async get_state() {
        libusb_fill_control_setup( _control_buffer, CTRL_DEVICE_TO_HOST, cmd_get_state, 0x0000, 0x0000, 72);
        return *this 
            / _control_transfer(_handle, _control_buffer, std::chrono::seconds(10)) 
            / &WorkerControl::parse_state;
    }

    Async parse_state() {
        libusb_device_handle* handle = _handle.get();
        unsigned char* data = &_control_buffer[LIBUSB_CONTROL_SETUP_SIZE];

        if (_control_transfer.get_result() < 3) {
            syslog(LOG_AUTH | LOG_ERR, "short sensor state response: %d",
                   _control_transfer.get_result());
            return async_throw(make_error(ErrorAwaitable::InternalError));
        }

        // 21.26.2.x
        if (data[0] != 21 || data[1] != 26 || data[2] != 2) {
            syslog(LOG_AUTH | LOG_ERR, "firmware version mismatch: %u.%u.%u",
                   data[0], data[1], data[2]);
            jinx_log_error() << "firmware version mismatch\n";
            return async_throw(make_error(ErrorAwaitable::InternalError));
        }

        // init
        libusb_fill_control_setup( _control_buffer, CTRL_HOST_TO_DEVICE, cmd_init, 0x0001, 0x0000, 4);
        
        data[0] = 0x10;
        data[1] = 0x2f;
        data[2] = 0x11;
        data[3] = 0x17;
        return *this
            / _control_transfer(handle, _control_buffer, std::chrono::seconds(30))
            / &WorkerControl::spawn;
    }

    Async spawn() {
        _pipe = std::make_shared<BIOPipe>();

        _tasks.emplace_back(
            task_new<TLSEventReader>(_pipe, &_event_queue)
        );
        
        _tasks.emplace_back(
            task_new<USBOutput>(_handle, _endpoint, _pipe)
        );
                
        _tasks.emplace_back(
            task_new<USBInput>(_handle, _endpoint, _pipe, &_event_queue)
        );

        _tasks.emplace_back(
            task_new<StartupWatchdog>(&_event_queue, &_ready, std::chrono::milliseconds(20000))
        );
        
        return get_event();
    }

    Async get_event() {
        return *this /_get_event(&_event_queue) / &WorkerControl::handle_event;
    }

    Async handle_event() {
        auto& event = _get_event.get_result();
        if (event._type == FPCEvent::FPC_Event) {
            switch(event._ev.code) {
                case ev_hello:
                    break;
                case ev_init_result:
                {
                    // discard init result

                    libusb_fill_control_setup( _control_buffer, CTRL_DEVICE_TO_HOST, cmd_get_tls_key, 0, 0, 1000);
                    return *this 
                        / _control_transfer(_handle, _control_buffer, std::chrono::seconds(10)) 
                        / &WorkerControl::parse_tls_key;
                }
                case ev_arm_result:
                    jinx_log_warning() << "tls event ev_arm_result" << std::endl;
                    break;
                case ev_dead_pixel_report:
                {
                    printf("dead pixel: \n");
                    for (auto& buf : event._buffers) {
                        auto iobuf = buf->slice_for_consumer();
                        for (int i = 0 ; i < iobuf._size; ++i) {
                            printf("%02hhx", reinterpret_cast<const char*>(iobuf.data())[i]);
                        }
                    }
                    printf("\ndead pixel end\n");
                    fflush(stdout);

                    return stop_sensor();
                }
                    break;
                case ev_tls:
                    syslog(LOG_AUTH | LOG_ERR, "unexpected TLS data event in control handler");
                    return async_throw(make_error(ErrorAwaitable::InternalError));
                case ev_finger_down:
                    if (_ready) {
                        syslog(LOG_AUTH | LOG_INFO, "sensor event: finger down");
                        return *this / _put_image(&_image_queue, FPCEvent{FPCEvent::FPP_FingerDown, {}, {}}) / &WorkerControl::delay_get_image;
                    }
                    break;
                case ev_finger_up:
                    syslog(LOG_AUTH | LOG_INFO, "sensor event: finger up");
                    jinx_log_warning() << "tls event ev_finger_up" << std::endl;
                    break;
                case ev_image:
                {
                    syslog(LOG_AUTH | LOG_INFO, "sensor event: image");
                    // static int n = 0;
                    // sleep(1);
                    // std::ostringstream oss;
                    // oss << n << ".data";
                    // ++n;
                    // std::ofstream out{oss.str(), std::ios::binary};
                    // printf("image: \n");
                    // for (auto& buf : event._buffers) {
                    //     auto iobuf = buf->slice_for_consumer();
                    //     out.write(reinterpret_cast<const char*>(iobuf.data()), iobuf.size()).abort_on(Failed_, "buffer overflow");
                    //     for (int i = 0 ; i < iobuf._size; ++i) {
                    //         printf("%02hhx", reinterpret_cast<const char*>(iobuf.data())[i]);
                    //     }
                    // }
                    // printf("\nimage end\n");
                    // fflush(stdout);
                    // return stop_arm();
                    // std::cout << "got image" << std::endl;
                    return *this 
                        / _put_image(&_image_queue, FPCEvent{FPCEvent::FPP_Image, {}, std::move(event._buffers)}) 
                        / &WorkerControl::delay_get_image;
                }
                    break;
                case ev_usb_logs:
                    jinx_log_warning() << "tls event ev_usb_logs" << std::endl;
                    break;
                case ev_tls_key:
                    jinx_log_warning() << "tls event ev_tls_key" << std::endl;
                    break;
                case ev_refresh_sensor:
                    jinx_log_warning() << "tls event ev_refresh_sensor" << std::endl;
                    break;
                default:
                    syslog(LOG_AUTH | LOG_WARNING, "unknown sensor event code: %u", event._ev.code);
                    jinx_log_error() << "unknown event code\n";
                    break;
            }

        } else if (event._type == FPCEvent::TLS_Ready) {
            _ready = true;
            syslog(LOG_AUTH | LOG_INFO, "sensor initialized, registering device");

            // initialize storage
            std::filesystem::path storage_path{GET_OPTION(std::string, "data-path")};
            if (not std::filesystem::exists(storage_path)) {
                std::filesystem::create_directory(storage_path);
            }
            storage_path /= device_unique_id + ".bin";

            _storage.init(storage_path.string(), _tls_key);

            _manager->start();
            _device_task = task_new<WorkerDevice>(
                &_event_queue, 
                &_image_queue, 
                _manager, 
                &_storage,
                device_unique_id);

            // process pending message
            _manager->get_dbus().dispatch();
            
            return stop_sensor();

        } else if (event._type == FPCEvent::FPP_StartSensor) {
            return start_sensor();

        } else if (event._type == FPCEvent::FPP_StopSensor) {
            return stop_sensor();
        }
        return get_event();
    }

    Async parse_tls_key() {
        auto data_length = _control_transfer.get_result();
        unsigned char* data = &_control_buffer[LIBUSB_CONTROL_SETUP_SIZE];
        if (data_length < static_cast<int>(sizeof(struct fpc_tls_key))) {
            syslog(LOG_AUTH | LOG_ERR, "short TLS key packet: %d", data_length);
            return async_throw(make_error(ErrorAwaitable::InternalError));
        }
        auto* hdr = reinterpret_cast<struct fpc_tls_key*>(data);
        auto fits = [data_length](unsigned int offset, unsigned int len) {
            return static_cast<size_t>(offset) <= static_cast<size_t>(data_length)
                and static_cast<size_t>(len) <= static_cast<size_t>(data_length) - static_cast<size_t>(offset);
        };
        if (hdr->magic != 0x0dec0ded
            or hdr->aad_len < 13
            or not fits(hdr->aad_offset, hdr->aad_len)
            or not fits(hdr->key_offset, hdr->key_len)
            or not fits(hdr->sig_offset, hdr->sig_len)
            or hdr->key_len == 0)
        {
            syslog(LOG_AUTH | LOG_ERR, "invalid TLS key packet");
            fprintf(stderr, "invalid tls key packet\n");
            return async_throw(make_error(ErrorAwaitable::InternalError));
        }

        if (memcmp("FPC TLS Keys", hdr->data + hdr->aad_offset, 13) != 0) {
            syslog(LOG_AUTH | LOG_ERR, "bad TLS key AAD");
            fprintf(stderr, "bad aad failed\n");
            return async_throw(make_error(ErrorAwaitable::InternalError));
        }

        if (not crypto::verify_tls_key(
            hdr->data + hdr->aad_offset, 
            hdr->aad_len, 
            hdr->data + hdr->key_offset, 
            hdr->key_len, 
            hdr->data + hdr->sig_offset, 
            hdr->sig_len))
        {
            syslog(LOG_AUTH | LOG_ERR, "bad TLS key signature");
            fprintf(stderr, "bad aad failed\n");
            return async_throw(make_error(ErrorAwaitable::InternalError));
        }
        unsigned char sealing_key[SHA256_DIGEST_LENGTH];
        crypto::sha256("FPC_SEALING_KEY", 16, sealing_key);

        std::vector<unsigned char> tls_key;
        EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
        if (ctx == nullptr) {
            syslog(LOG_AUTH | LOG_ERR, "unable to allocate OpenSSL cipher context");
            return async_throw(make_error(ErrorAwaitable::InternalError));
        }

        if (hdr->key_len % AES_BLOCK_SIZE != 0) {
            EVP_CIPHER_CTX_free(ctx);
            syslog(LOG_AUTH | LOG_ERR, "invalid TLS key length: %u", hdr->key_len);
            return async_throw(make_error(ErrorAwaitable::InternalError));
        }

        int ok = EVP_DecryptInit_ex(ctx, EVP_aes_256_cbc(), nullptr, sealing_key, nullptr);
        if (ok == 1) {
            // The sensor sends the raw key encrypted in CBC mode without
            // PKCS#7 padding. Matching the original decoder is important.
            EVP_CIPHER_CTX_set_padding(ctx, 0);
        }
        tls_key.resize(static_cast<size_t>(hdr->key_len) + EVP_MAX_BLOCK_LENGTH);
        int out_len = 0;
        if (ok == 1) {
            ok = EVP_DecryptUpdate(
                ctx,
                tls_key.data(),
                &out_len,
                hdr->data + hdr->key_offset,
                static_cast<int>(hdr->key_len));
        }
        int final_len = 0;
        if (ok == 1) {
            ok = EVP_DecryptFinal_ex(
                ctx,
                tls_key.data() + out_len,
                &final_len);
        }
        EVP_CIPHER_CTX_free(ctx);

        if (ok != 1 or out_len + final_len == 0) {
            syslog(LOG_AUTH | LOG_ERR, "unable to decrypt TLS key packet");
            return async_throw(make_error(ErrorAwaitable::InternalError));
        }
        tls_key.resize(static_cast<size_t>(out_len + final_len));

        _tls_key = std::move(tls_key);
        _pipe->set_tls_key(_tls_key);
        
        libusb_fill_control_setup( _control_buffer, CTRL_HOST_TO_DEVICE, cmd_tls_init, 0x0001, 0, 0);
        return *this 
            / _control_transfer(_handle, _control_buffer, std::chrono::seconds(10)) 
            / &WorkerControl::get_event;        
    }

    Async delay_get_image() {
        return *this / _sleep(std::chrono::milliseconds(50)) / &WorkerControl::get_image;
    }

    Async get_image() {
        // get image
        libusb_fill_control_setup( _control_buffer, CTRL_HOST_TO_DEVICE, cmd_get_img, 0x0000, 0x0000, 0);
        
        return *this 
            / _control_transfer(_handle, _control_buffer, std::chrono::seconds(10)) 
            / &WorkerControl::get_event;
    }

    Async start_sensor() {
        libusb_fill_control_setup( _control_buffer, CTRL_HOST_TO_DEVICE, cmd_arm, 0x0001, 0x0000, 4);
        
        unsigned char* data = &_control_buffer[LIBUSB_CONTROL_SETUP_SIZE];
        data[0] = 0x11;
        data[1] = 0x2f;
        data[2] = 0x11;
        data[3] = 0x17;
        return *this 
            / _control_transfer(_handle, _control_buffer, std::chrono::seconds(10)) 
            / &WorkerControl::sensor_armed;
    }

    Async sensor_armed() {
        syslog(LOG_AUTH | LOG_INFO, "sensor armed");
        return get_event();
    }

    Async stop_sensor() {
        libusb_fill_control_setup( _control_buffer, CTRL_HOST_TO_DEVICE, cmd_arm, 0x0001, 0x0000, 4);
        unsigned char* data = &_control_buffer[LIBUSB_CONTROL_SETUP_SIZE];
        data[0] = 0x12;
        data[1] = 0x2f;
        data[2] = 0x11;
        data[3] = 0x17;
        return *this 
            / _control_transfer(_handle, _control_buffer, std::chrono::seconds(10)) 
            / &WorkerControl::fpc_abort;
    }

    Async fpc_abort() {
        // get dead pixel
        libusb_fill_control_setup( _control_buffer, CTRL_HOST_TO_DEVICE, cmd_abort, 0x0000, 0x0000, 0);
        
        return *this 
            / _control_transfer(_handle, _control_buffer, std::chrono::seconds(10)) 
            / &WorkerControl::end_session;
    }

    Async end_session() {
        // get dead pixel
        libusb_fill_control_setup( _control_buffer, CTRL_HOST_TO_DEVICE, cmd_fingerprint_sesson_off, 0x0000, 0x0000, 0);
        
        return *this 
            / _control_transfer(_handle, _control_buffer, std::chrono::seconds(10)) 
            / &WorkerControl::sensor_disarmed;
    }

    Async sensor_disarmed() {
        syslog(LOG_AUTH | LOG_INFO, "sensor disarmed");
        return get_event();
    }
    
    Async get_kpi() {
        // get kpi
        libusb_fill_control_setup( _control_buffer, CTRL_DEVICE_TO_HOST, cmd_get_kpi, 0x0000, 0x0000, 28);
        
        return *this 
            / _control_transfer(_handle, _control_buffer, std::chrono::seconds(10)) 
            / &WorkerControl::parse_kpi;
    }

    Async parse_kpi() {
        unsigned char* data = &_control_buffer[LIBUSB_CONTROL_SETUP_SIZE];
        printf("kpi: \n");
        for (int i = 0 ; i < 28; ++i) {
            printf("%02hhx", data[i]);
        }
        printf("\nkpi end\n");
        fflush(stdout);

        // get dead pixel
        libusb_fill_control_setup( _control_buffer, CTRL_HOST_TO_DEVICE, cmd_get_dead_pixel, 0x0000, 0x0000, 0);
        
        return *this 
            / _control_transfer(_handle, _control_buffer, std::chrono::seconds(10)) 
            / &WorkerControl::get_event;
    }
};

static void start(fingerpp::Manager* manager, fingerpp::USBDeviceInfo* info, USBDeviceHandle&& handle)
{
    manager->get_loop().task_new<WorkerControl>(manager, info, std::move(handle));
}

static void device_attached(fingerpp::Manager* manager, fingerpp::USBDeviceInfo* info, libusb_device* device, libusb_device_descriptor* desc, bool connected)
{
    if (connected and not info->_attached) {
        USBDeviceHandle handle{};
        int ret = libusb_open(device, handle.address());
        if (ret != 0 or handle == nullptr) {
            syslog(LOG_AUTH | LOG_ERR, "unable to open sensor %04x:%04x: %s, retrying",
                   info->_vendor, info->_product, libusb_error_name(ret));
            std::cerr << "Unable open device " << std::hex << info->_vendor << ":" << info->_product
                      << ": " << libusb_error_name(ret) << std::endl;
            manager->get_loop().task_new<RetryTask>(
                manager,
                info,
                std::chrono::milliseconds(2000),
                5);
            return;
        }
        start(manager, info, std::move(handle));
    }
}

static fingerpp::USBDeviceInfo _device {
    ._vendor = 0x10a5,
    ._product = 0x9201,
    ._callback = device_attached
};

static struct Register {
    Register() {
        fingerpp::Manager::add_usb_device(&_device);
    }
} register_t{};

} // fpc9201
