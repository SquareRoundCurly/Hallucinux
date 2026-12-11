(module
  (func $double (param $x i32) (result i32)
    (i32.add (local.get $x) (local.get $x)))
  (func $affine (param $x i32) (param $bias i32) (result i32) (local $saved i32)
    (local.set $saved (call $double (local.get $x)))
    (i32.add (local.get $saved) (local.get $bias)))
  (func (export "main") (param $n i32) (result i32)
    ;; Preserve a caller operand while nested functions execute.
    i32.const 5
    local.get $n
    i32.const 7
    call $affine
    i32.add))
