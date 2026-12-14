"""Inputs for the Goal 012 Qwen2.5 experiment, separate from the 135M control."""

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
FILES = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}
SIZES = {
    "config.json": 659,
    "tokenizer.json": 7_031_645,
    "tokenizer_config.json": 7_305,
    "model.safetensors": 988_097_824,
}
FORMAT = "neural-vm.linux-qwen2.5-lora.v1"
ROUTED = "neural-vm.linux-qwen2.5-gated.v1"
FORMATS = (FORMAT, ROUTED)
