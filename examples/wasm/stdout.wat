(module
  (import "env" "putchar" (func $putchar (param i32)))
  (func $digit (param $n i32)
    (call $putchar (i32.add (local.get $n) (i32.const 48))))
  ;; Print two decimal digits. The caller supplies a product in 0..99.
  ;; Conversion uses guest subtraction, comparisons, control flow and calls.
  (func $two_digits (param $n i32) (local $tens i32)
    (block $done
      (loop $divide
        (br_if $done (i32.lt_u (local.get $n) (i32.const 10)))
        (local.set $n (i32.sub (local.get $n) (i32.const 10)))
        (local.set $tens (i32.add (local.get $tens) (i32.const 1)))
        (br $divide)))
    (call $digit (local.get $tens))
    (call $digit (local.get $n)))
  (func (export "main") (param $a i32) (param $b i32) (result i32) (local $product i32)
    (local.set $product (i32.mul (local.get $a) (local.get $b)))
    (call $putchar (i32.const 114))
    (call $putchar (i32.const 61))
    (call $two_digits (local.get $product))
    (call $putchar (i32.const 10))
    local.get $product))
