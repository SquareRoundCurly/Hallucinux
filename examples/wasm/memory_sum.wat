(module
  (memory (export "memory") 1 1)
  (data (i32.const 16) "\01\00\00\00\02\00\00\00\03\00\00\00\04\00\00\00")
  (func $sum (param $ptr i32) (param $count i32) (result i32) (local $total i32)
    (block $done (loop $again
      (br_if $done (i32.eqz (local.get $count)))
      (local.set $total (i32.add (local.get $total) (i32.load (local.get $ptr))))
      (local.set $ptr (i32.add (local.get $ptr) (i32.const 4)))
      (local.set $count (i32.sub (local.get $count) (i32.const 1)))
      br $again))
    local.get $total)
  (func (export "main") (param i32 i32) (result i32)
    local.get 0 local.get 1 call $sum))
