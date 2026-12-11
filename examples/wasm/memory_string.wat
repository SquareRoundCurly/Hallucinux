(module
  (import "env" "putchar" (func $putchar (param i32)))
  (memory (export "memory") 1 1)
  (data (i32.const 64) "hello\0a\00")
  ;; NUL-terminated guest byte loop; memory bounds still apply.
  (func $print (param $ptr i32) (result i32) (local $byte i32) (local $length i32)
    (block $done (loop $again
      (local.set $byte (i32.load8_u (local.get $ptr)))
      (br_if $done (i32.eqz (local.get $byte)))
      (call $putchar (local.get $byte))
      (local.set $ptr (i32.add (local.get $ptr) (i32.const 1)))
      (local.set $length (i32.add (local.get $length) (i32.const 1)))
      br $again))
    local.get $length)
  (func (export "main") (param $index i32) (param $byte i32) (result i32)
    (i32.store8 offset=64 (local.get $index) (local.get $byte))
    (call $print (i32.const 64))))
