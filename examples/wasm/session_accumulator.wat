(module
  (memory (export "memory") 1 1)
  ;; The host supplies only delta. The guest reads and updates its persistent word.
  (func (export "main") (param $delta i32) (result i32) (local $sum i32)
    (local.set $sum (i32.add (i32.load (i32.const 0)) (local.get $delta)))
    (i32.store (i32.const 0) (local.get $sum))
    local.get $sum))
