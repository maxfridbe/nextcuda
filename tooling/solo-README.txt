A single-model nextcuda server: one model, its kernels inside the program. Nothing else to install but the driver.

Needs: an NVIDIA GPU (Ampere or newer; the NVFP4 models are fastest on Blackwell, RTX 50xx) and its driver (580 or
newer for CUDA 13); the model's files (the program downloads them - curl is on Linux and on Windows 10 and newer).
cuBLAS is not needed: the program's own tensor-core products stand in for it (where the CUDA toolkit is installed,
its cuBLAS is used, at the same speed).

Start it with no arguments: it asks where the model's files are (or downloads them), which GPU, how much context and
which address, and saves that for the next start. Or give it all on the command line; --help lists it:

  ./nextcuda_qwen4_nvfp4 --download --models ~/nextcuda/models --gpu 0 --ctx 32768 --port 8085
  nextcuda_qwen4_nvfp4.exe setup

The API is OpenAI's: http://127.0.0.1:8085/v1/chat/completions
