(module
  (memory (export "memory") 1 1)
  (func (export "main") (param $address i32) (param $value i32) (result i32)
    (i32.store8 offset=4294967295 (local.get $address) (local.get $value))
    (i32.load8_u (local.get $address))))
