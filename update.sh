#!/bin/bash
# Скрипт обновления fingerprint-ocv
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_BIN="$SCRIPT_DIR/build/src/fingerprint-ocv"
INSTALL_PATH="/opt/fingerpp/bin/fingerpp"
BACKUP_PATH="/opt/fingerpp/bin/fingerpp.bak"

echo "=== Обновление fingerprint-ocv ==="

# Проверка что бинарник существует
if [ ! -f "$BUILD_BIN" ]; then
    echo "Ошибка: бинарник не найден: $BUILD_BIN"
    echo "Сначала выполни: ./build.sh"
    exit 1
fi

# Проверка прав root
if [ "$EUID" -ne 0 ]; then
    echo "Ошибка: нужен root для установки"
    echo "Выполни: sudo $0"
    exit 1
fi

# Остановка сервиса
echo "Остановка fprintd.service..."
systemctl stop fprintd.service || true

# Бэкап текущей установленной версии
if [ -f "$INSTALL_PATH" ]; then
    echo "Создание бэкапа..."
    cp "$INSTALL_PATH" "$BACKUP_PATH"
    echo "Бэкап: $BACKUP_PATH"
fi

# Копирование нового бинарника
echo "Копирование нового бинарника..."
cp "$BUILD_BIN" "$INSTALL_PATH"
echo "Установлен: $INSTALL_PATH"

# Перечитывание конфигурации systemd (в том числе fingerprint-ocv.service)
echo "Перечитывание конфигурации systemd..."
systemctl daemon-reload

# Запуск сервиса
echo "Запуск fprintd.service..."
systemctl start fprintd.service

# Ждём, пока сервис стабильно продержится активным. systemd может
# автоматически перезапустить процесс после короткого сбоя (например,
# после обрыва USB/TLS при перезапуске).
echo "Ожидание стабильного запуска..."
stable=0
for _ in $(seq 1 20); do
    sleep 1
    if systemctl is-active --quiet fprintd.service; then
        stable=$((stable + 1))
    else
        stable=0
    fi
    if [ "$stable" -ge 3 ]; then
        echo ""
        echo "=== Успешно обновлено ==="
        echo "Логи: journalctl -u fprintd.service -f"
        exit 0
    fi
done

echo ""
echo "=== ОШИБКА: сервис не запустился стабильно ==="
echo "Последние логи:"
journalctl -u fprintd.service --no-pager -n 50
echo "Откат на бэкап..."
cp "$BACKUP_PATH" "$INSTALL_PATH"
systemctl restart fprintd.service
echo "Откат выполнен."
exit 1
