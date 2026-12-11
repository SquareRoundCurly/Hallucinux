(module
  (memory (export "memory") 1 1)
  (func (export "main") (param $delta i32) (result i32) (local $old i32)
    (local.set $old (memory.grow (local.get $delta)))
    (if (i32.ne (memory.size) (i32.const 1)) (then unreachable))
    local.get $old))
