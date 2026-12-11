(module
  (func $choose (param $n i32) (result i32)
    (if (i32.lt_s (local.get $n) (i32.const 0))
      (then (return (i32.const -1))))
    (if (result i32) (i32.eqz (local.get $n))
      (then (i32.const 100))
      (else (i32.sub (local.get $n) (i32.const 1)))))
  (func (export "main") (param $n i32) (result i32)
    (call $choose (local.get $n))))
