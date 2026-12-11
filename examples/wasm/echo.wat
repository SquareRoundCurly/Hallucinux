(module
  (import "env" "putchar" (func $putchar (param i32)))
  (func (export "main") (param $byte i32)
    (call $putchar (local.get $byte))))
