(module
  (import "env" "putchar" (func $putchar (param i32)))
  (func (export "main") (param $n i32) (result i32)
    (call $putchar (i32.const 65))
    (if (i32.eqz (local.get $n)) (then unreachable))
    local.get $n))
