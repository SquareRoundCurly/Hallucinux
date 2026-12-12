(module
  (import "env" "putchar" (func $putchar (param i32)))
  (memory (export "memory") 1 1)
  ;; main(ptr, length) consumes bytes entirely inside [1024, 2048).
  ;; Commands are exact ASCII read / clear, or write SPACE / append SPACE
  ;; followed by arbitrary raw bytes (including NUL and newline).
  ;; Persistent storage: u32 length at 0, up to 1024 bytes at 4096.
  ;; Returns the stored length, or -1 malformed command, -2 input range,
  ;; -3 storage capacity, -4 corrupt stored length. Errors produce no stdout
  ;; and never change persistent storage. Only read emits bytes, without newline.
  ;; write/clear change the logical length; bytes after that length are retained.
  (func (export "main") (param $ptr i32) (param $length i32) (result i32)
    (local $old i32) (local $prefix i32) (local $append i32)
    (local $payload i32) (local $start i32) (local $index i32) (local $new i32)
    ;; Subtraction after checking ptr avoids unsigned addition overflow.
    (if (i32.or (i32.lt_u (local.get $ptr) (i32.const 1024))
                (i32.lt_u (i32.const 2048) (local.get $ptr)))
      (then (return (i32.const -2))))
    (if (i32.lt_u (i32.sub (i32.const 2048) (local.get $ptr)) (local.get $length))
      (then (return (i32.const -2))))
    (local.set $old (i32.load (i32.const 0)))
    (if (i32.lt_u (i32.const 1024) (local.get $old))
      (then (return (i32.const -4))))
    (if (i32.eq (local.get $length) (i32.const 4))
      (then
        (if (i32.eq (i32.load (local.get $ptr)) (i32.const 0x64616572))
          (then
            (block $read_done (loop $read_next
              (br_if $read_done (i32.eq (local.get $index) (local.get $old)))
              (call $putchar (i32.load8_u offset=4096 (local.get $index)))
              (local.set $index (i32.add (local.get $index) (i32.const 1)))
              br $read_next))
            (return (local.get $old))))))
    (if (i32.eq (local.get $length) (i32.const 5))
      (then
        (if (i32.and (i32.eq (i32.load (local.get $ptr)) (i32.const 0x61656c63))
                     (i32.eq (i32.load8_u offset=4 (local.get $ptr)) (i32.const 114)))
          (then
            (i32.store (i32.const 0) (i32.const 0))
            (return (i32.const 0))))))
    (if (i32.eqz (i32.lt_u (local.get $length) (i32.const 6)))
      (then
        (if (i32.and (i32.eq (i32.load (local.get $ptr)) (i32.const 0x74697277))
                     (i32.eq (i32.load16_u offset=4 (local.get $ptr)) (i32.const 0x2065)))
          (then (local.set $prefix (i32.const 6))))))
    (if (i32.eqz (i32.lt_u (local.get $length) (i32.const 7)))
      (then
        (if (i32.and
              (i32.eq (i32.load (local.get $ptr)) (i32.const 0x65707061))
              (i32.and
                (i32.eq (i32.load16_u offset=4 (local.get $ptr)) (i32.const 0x646e))
                (i32.eq (i32.load8_u offset=6 (local.get $ptr)) (i32.const 32))))
          (then
            (local.set $prefix (i32.const 7))
            (local.set $append (i32.const 1))))))
    (if (i32.eqz (local.get $prefix)) (then (return (i32.const -1))))
    (if (local.get $append) (then (local.set $start (local.get $old))))
    (local.set $payload (i32.sub (local.get $length) (local.get $prefix)))
    (if (i32.lt_u (i32.sub (i32.const 1024) (local.get $start)) (local.get $payload))
      (then (return (i32.const -3))))
    (local.set $new (i32.add (local.get $start) (local.get $payload)))
    (block $write_done (loop $write_next
      (br_if $write_done (i32.eq (local.get $index) (local.get $payload)))
      (i32.store8
        (i32.add (i32.const 4096) (i32.add (local.get $start) (local.get $index)))
        (i32.load8_u (i32.add (local.get $ptr) (i32.add (local.get $prefix) (local.get $index)))))
      (local.set $index (i32.add (local.get $index) (i32.const 1)))
      br $write_next))
    (i32.store (i32.const 0) (local.get $new))
    local.get $new))
