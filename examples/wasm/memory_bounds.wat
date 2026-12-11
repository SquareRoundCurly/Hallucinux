(module
  (import "env" "putchar" (func $putchar (param i32)))
  (memory (export "memory") 1 1)
  (func (export "main") (param $address i32) (param $value i32) (result i32)
    (call $putchar (i32.const 65))
    (i32.store (local.get $address) (local.get $value))
    (i32.load offset=1 (local.get $address))))
