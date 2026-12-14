#!/system/bin/sh
SKIPUNZIP=0
ui_print "- Installing TFT UE5 Direct RPC Bridge"
set_perm_recursive "$MODPATH" 0 0 0755 0644
set_perm "$MODPATH/zygisk/arm64-v8a.so" 0 0 0644
