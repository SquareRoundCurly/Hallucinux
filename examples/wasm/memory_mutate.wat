(module
  (memory (export "memory") 1 1)
  (data (i32.const 16) "\01\00\00\00\02\00\00\00\03\00\00\00\04\00\00\00")
  (func $increment (param $ptr i32) (param $delta i32) (result i32)
    (i32.store (local.get $ptr) (i32.add (i32.load (local.get $ptr)) (local.get $delta)))
    (i32.load (local.get $ptr)))
  (func (export "main") (param $index i32) (param $delta i32) (result i32)
    (call $increment (i32.add (i32.const 16) (i32.mul (local.get $index) (i32.const 4))) (local.get $delta))))
