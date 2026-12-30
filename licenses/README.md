# Licenses

- Code of upstream llama.cpp: MIT, see [LICENSE](../LICENSE).
- All PRs and code of this fork on top of upstream: GNU Affero General Public License, version 3 only, see [COPYING](../COPYING) (the same license as [LICENSE-Unsloth-AGPL-3.0](LICENSE-Unsloth-AGPL-3.0)) and [NOTICE](../NOTICE).
  - New files have `SPDX-License-Identifier: AGPL-3.0-only` in their first lines.
  - Upstream files with changes of this fork are `AGPL-3.0-only AND MIT`: the changes are AGPL-3.0, the rest stays MIT.
- Inkling 1 and DiffusionGemma, which are also offered to upstream: MIT.
- Code of other projects and people: the license named in the file, in its PR, or in the table below.

## Other projects

"Code" means that code or data of the project is in this repository or in the PRs of its builds. "Reference" means design, ideas or a comparison: no code was copied.

| File | Project | License | What it stands for |
|---|---|---|---|
| [LICENSE-llama.cpp](LICENSE-llama.cpp) | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT | Code: the base of this fork, and PRs of its contributors. The same text as [LICENSE](../LICENSE). |
| [LICENSE-llama.cpp-potto007](LICENSE-llama.cpp-potto007) | [potto007/llama.cpp](https://github.com/potto007/llama.cpp), a fork by Paul Otto | MIT | Code: CUDA kernels for Qwen4 and for sampling. |
| [LICENSE-llama.cpp-LXD-8](LICENSE-llama.cpp-LXD-8) | [LXD-8/llama.cpp](https://github.com/LXD-8/llama.cpp), a fork by LXD-8 | MIT | Code: a matrix product for Apple M5. |
| [LICENSE-mlx](LICENSE-mlx) | [MLX](https://github.com/ml-explore/mlx) | MIT | Code: the layout of the same matrix product. |
| [LICENSE-glimmer-turbo](LICENSE-glimmer-turbo) | [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) | MIT | Code: tree drafts and 4-bit kernels. |
| [LICENSE-Strata](LICENSE-Strata) | [Strata](https://github.com/Niko1221/Strata) | MIT | Code: AMD kernels. |
| [LICENSE-PolyStrata](LICENSE-PolyStrata) | [PolyStrata](https://github.com/simplexai-labs/PolyStrata) | MIT | Code: AMD matrix kernels. |
| [LICENSE-llama-cpp-rdna-boosts](LICENSE-llama-cpp-rdna-boosts) | [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | MIT | Code: a table of settings for AMD attention kernels. |
| [LICENSE-chonk.cpp](LICENSE-chonk.cpp) | [chonk.cpp](https://github.com/V3sr/chonk.cpp) | MIT | Code: a graph order for NemoChonk. |
| [LICENSE-DeepSeek-V4.1](LICENSE-DeepSeek-V4.1) | [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | MIT | Code: its chat template. |
| [LICENSE-jsonhpp](LICENSE-jsonhpp) | [JSON for Modern C++](https://github.com/nlohmann/json) | MIT | Code: comes with upstream llama.cpp. |
| [LICENSE-vllm](LICENSE-vllm) | [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | Reference, no code copied: the order in which requests wait when memory is short, and results to compare with. |
| [LICENSE-sglang](LICENSE-sglang) | [SGLang](https://github.com/sgl-project/sglang) | Apache-2.0 | Reference, no code copied: results to compare with. |
| [LICENSE-transformers](LICENSE-transformers) | [Transformers](https://github.com/huggingface/transformers) | Apache-2.0 | Reference, no code copied: results to compare with. The model converter uses it as a Python package. |
| [LICENSE-exllamav3](LICENSE-exllamav3) | [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | MIT | Reference, no code copied. |

Only an idea, no code copied, no file here: [Splash](https://github.com/incoai/splash) (Apache-2.0, prompt blocks on Apple GPUs) and [basalt](https://github.com/jesdga95/basalt) (MIT, overlapping GPU work).

The source and the packages of a release have the files of the projects whose code is in them. The four reference files and `LICENSE-llama.cpp` are only on master. `LICENSE-shaderc` comes with the source of newer upstream versions.

## People

Their commits or ports keep the MIT license of llama.cpp (the text of [LICENSE](../LICENSE)); each PR says which part is theirs.

- From ggml-org/llama.cpp: Aman Gupta, eauchs, Gaurav Garg, Kang Minchul, Piotr Wilkin, Saad H Ilkal, Tomi Lehto, Xuan-Son Nguyen, and the authors of the upstream PRs that are ported here.
- To this fork: AlbertoLMa, Antonio Alvino, aradzombie, Etherll, Nilay Yadav, Pamodha Thulana Kannangara, Tom Skeggs.
