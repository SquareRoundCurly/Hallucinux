(module
  (memory (export "memory") 1 1)
  (func (export "main") (param $address i32) (param $value i32) (result i32)
    (i32.store (local.get $address) (local.get $value))
    i32.const 0
    local.get $address i32.load i32.xor
    local.get $address i32.load8_s i32.xor
    local.get $address i32.load8_u i32.xor
    local.get $address i32.load16_s i32.xor
    local.get $address i32.load16_u i32.xor
    (i32.store8 offset=1 (local.get $address) (local.get $value))
    (i32.store16 offset=2 (local.get $address) (local.get $value))
    local.get $address i32.load i32.xor))
