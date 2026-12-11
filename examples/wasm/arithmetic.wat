(module
  ;; Wrapping i32 arithmetic with two runtime parameters.
  (func (export "main") (param $a i32) (param $b i32) (result i32)
    (i32.xor
      (i32.add (i32.mul (local.get $a) (local.get $b)) (local.get $a))
      (local.get $b))))
