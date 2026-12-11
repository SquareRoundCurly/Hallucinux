(module
  (memory (export "memory") 1 1)
  (data (i32.const 64) "abcdefghij")
  ;; A forward byte loop: overlap follows this loop, not memmove semantics.
  (func (export "main") (param $dst i32) (param $src i32) (param $count i32) (result i32)
    (local $copied i32)
    (block $done (loop $again
      (br_if $done (i32.eqz (local.get $count)))
      (i32.store8 (local.get $dst) (i32.load8_u (local.get $src)))
      (local.set $dst (i32.add (local.get $dst) (i32.const 1)))
      (local.set $src (i32.add (local.get $src) (i32.const 1)))
      (local.set $count (i32.sub (local.get $count) (i32.const 1)))
      (local.set $copied (i32.add (local.get $copied) (i32.const 1)))
      br $again))
    local.get $copied))
