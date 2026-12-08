# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: 1 thành viên (chạy end-to-end trên VPS) · Máy: Oracle Cloud ARM64 VPS (4 vCPU ARM Neoverse-N1, 22 GiB RAM, không GPU, Linux 6.12 aarch64) · Engine + phiên bản: `llama.cpp` `version: 1.1.1-dev` (build 1, commit `b40e0de`, build native từ tag `b13070`, `llama-server` / `llama-bench` / `llama-perplexity`)
Model: Qwen3-0.6B (chạy tier `smoke` thay cho Qwen3-8B vì VPS chỉ có 4 nhân CPU ARM, không GPU) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng **`llama-server`** (`llama.cpp b13070`) với **`Qwen3-0.6B-Q8_0`**, **`-np 1`**, **`-t 1`**, **`--flash-attn off`**, và bố cục prompt **A** (giữ khối system + 18 tool cố định ở đầu, đặt thời gian và câu hỏi ở cuối). Trên 1 nhân CPU Neoverse-N1 với SLO đã hiệu chỉnh cho CPU (`TTFT p95 ≤ 18.0 s · ITL ≤ 350 ms` ở `n_predict=16`), `-np 1` đạt **knee = 0.04 req/s** (`p95 TTFT = 17.09 s`, `ITL p50 = 200 ms`, `goodput` tại knee `0.038 req/s`, `goodput max = 0.058 req/s` ở `0.085 req/s`). **`Qwen3-0.6B-Q8_0` QUA gate** cả cửa 1 lẫn cửa 3; **`Qwen3-0.6B-Q4_K_M` TRƯỢT gate** (KLD `0.0611 > 0.05`, trùng top-1 `86.32 % < 88 %`, tụt `13.3` điểm % tiếng Việt) và cũng không nhanh hơn `Q8_0` ở decode trên 1 nhân CPU ARM (`17.71` vs `17.74 t/s`), nên chọn `Q8_0`.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-0.6B-Q8_0` | `results/quant.json` |
| Số slot (-np) | `1` (`-t 1`, `--flash-attn off`, `cache-ram 512`) | `results/sweep.json` |
| Knee dưới SLO (req/s) | `0.04` (goodput tại knee `0.038` req/s, max `0.058` req/s) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 18.0 s · ITL ≤ 350 ms | |

## 1 · KV calculator

Công thức cho standard GQA attention: `bytes/token = 2 (K, V) × layers × kv_heads × head_dim × bytes_per_element` (với `f16` = 2 B, `q8_0` = 34/32 B, `q4_0` = 18/32 B; hàm từ chối hybrid/sliding-window/MLA). Tính trên cả 5 config trong `data/configs/`:

| Config | Layers | KV heads | Head dim | B/token (`f16`) | MiB @ `4096` (`f16`) | MiB @ `32k` (`f16`) |
|---|---|---|---|---|---|---|
| `Qwen3-0.6B.json` | 28 | 8 | 128 | 114.688 | 448,0 | 3.584,0 |
| `Qwen3-1.7B.json` | 28 | 8 | 128 | 114.688 | 448,0 | 3.584,0 |
| `Qwen3-4B.json` | 36 | 8 | 128 | 147.456 | 576,0 | 4.608,0 |
| `Qwen3-8B.json` | 36 | 8 | 128 | 147.456 | 576,0 | 4.608,0 |
| `Qwen3-14B.json` | 40 | 8 | 128 | 163.840 | 640,0 | 5.120,0 |

Đối chiếu với `llama-server -v` chạy `Qwen3-0.6B-Q4_K_M.gguf` ở `-c 4096`:
- `f16`: tính **448,00 MiB** · server báo **448,00 MiB** · lệch **+0,00 %**
- `q8_0` (`-fa on`): tính **238,00 MiB** · server báo **238,00 MiB** · lệch **+0,00 %**
- `q4_0` (`-fa on`): tính **126,00 MiB** · server báo **126,00 MiB** · lệch **+0,00 %**

Lệch 0 % vì Qwen3 dùng GQA thuần túy (`use_sliding_window: false`, mọi layer đều là `full_attention`), nên dung lượng KV cấp phát tỉ lệ tuyến tính đúng theo công thức. (Lưu ý: dòng đầu `CPU KV buffer size = 0.00 MiB` là dry-run "fit" của `llama-server`; dòng cấp phát thật in ở lượt thứ hai).

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** Bố cục A (khối cố định ~2.990 token ở đầu) sẽ hit prefix cache và chỉ tính lại ~42 token cuối (`TTFT < 0,5 s` nếu không vướng tải nền), còn bố cục B (đặt giờ lên đầu) làm đổi token ngay đầu prompt nên miss toàn bộ cache và phải prefill lại ~3.018 token (chậm hơn nhiều lần); `--cache-reuse 256` sẽ không cứu được B vì token thay đổi nằm ở prompt mới, nhưng sẽ cứu được trong thí nghiệm `--trim-demo` khi chỉ cắt bỏ đoạn ghi chú ở đầu.

**Kết quả đo thật** (20 lượt, `Qwen3-0.6B-Q4_K_M`, `-c 8192 -np 1 --n-predict 8`, 4 thread mặc định trước khi pin 1 nhân):

| Biến thể | TTFT trung vị | `prompt_n` trung vị | `cache_n` trung vị | Ghi chú |
|---|---|---|---|---|
| `A·reuse 0` | **4.327** ms (`4.33` s) | 42,5 | 2.990 | Khớp 98,6 % prefix cache |
| `B·reuse 0` | **38.545** ms (`38.55` s) | 3.018,5 | 14 | Miss gần như toàn bộ cache |
| `B·reuse 256` | **28.296** ms (`28.30` s) | 3.018,5 | 14 | Vẫn miss hệt `B·reuse 0` |

**Thí nghiệm `--trim-demo`** (bỏ đoạn ghi chú ca trước ở đầu prompt thay vì đổi token):
- `--cache-reuse 0`: `39.705` ms (`prompt_n = 3.000`, `cache_n = 3`)
- `--cache-reuse 256`: **592** ms (`prompt_n = 1`, `cache_n = 3.002`)

**Đối chiếu dự đoán:** Dự đoán hướng đi đúng hoàn toàn. `B·reuse 0` chậm hơn `A·reuse 0` khoảng **8,9×** (`38,5 s` vs `4,3 s`) và `cache_n` rơi từ `2.990` xuống `14`. `--cache-reuse 256` **không** cứu được B (`cache_n` vẫn là `14`, `prompt_n = 3.018,5` — mức chênh TTFT `28,3 s` vs `38,5 s` là do tải nền khác trên VPS đã giảm lúc chạy `B·reuse 256`, không phải do cache hit), trong khi ở `--trim-demo` thì `reuse 256` kéo `cache_n` từ `3` lên `3.002` và giảm TTFT **67×**.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo lúc `2026-12-08T18:00:14`): **`max_mean_kld ≤ 0.05`**, **`min_same_top_pct ≥ 88 %`**, **`max_vi_drop_pts ≤ 5` điểm %** so với bản 16-bit. Lý do: trợ lý vận hành phải trích đúng mã đơn, biển số và gọi tool chính xác nên phân phối token cần bám sát bản 16-bit và không tụt quá 1–2/30 câu tiếng Việt.

Cấu hình đo: pin cứng **1 nhân CPU** (`taskset -c 0 -t 1 -tb 1`, `LLAMA_ARG_CACHE_RAM=512`), `llama-bench` lặp **3 lần** (`pp512`, `tg128`), KLD **8 chunk × 512 token** so với `Qwen3-0.6B-F16.kld`, và 30 task tiếng Việt greedy (`temperature=0`, `seed=0`). *(Chọn `F16` làm bản chuẩn 16-bit thay `BF16` vì Neoverse-N1 không có tập lệnh SIMD BF16 nên `BF16` chạy scalar chỉ được ~1,4 t/s prefill và ~1,1 t/s decode, trong khi `F16` đạt 9,5 / 5,8 t/s).*

| Bản | GiB | `tg128` t/s (± std) | `pp512` t/s (± std) | Mean KLD | Top-1 % | VN /30 (%) | Tụt vs F16 | Gate |
|---|---|---|---|---|---|---|---|---|
| `Qwen3-0.6B-Q4_K_M` | 0.37 | 17.71 ± 0.03 | 53.1 ± 0.1 | 0.0611 | 86.32 | 18/30 (60.0 %) | 13.3 pts | **TRƯỢT** |
| `Qwen3-0.6B-Q8_0` | 0.60 | 17.74 ± 0.05 | 74.4 ± 0.2 | 0.0014 | 97.60 | 21/30 (70.0 %) | 3.3 pts | **QUA** |
| `Qwen3-0.6B-F16` | 1.12 | 5.81 ± 0.00 | 9.5 ± 0.0 | 0.0000 | 100.00 | 22/30 (73.3 %) | 0.0 pts | **QUA** |

Nhận xét:
- `Q4_K_M` **trượt cả hai cửa**: KLD `0.0611 > 0.05`, top-1 `86.32 % < 88 %`, và tụt `13.3` điểm % (`4` câu) trên tiếng Việt.
- `Q8_0` **qua tất cả các cửa** (`KLD 0.0014`, top-1 `97.60 %`, chỉ kém F16 `1` câu = `3.3` điểm % ≤ `5`).
- Trên CPU ARM Neoverse-N1 với 1 nhân (`sdot`), quant hóa từ `F16` → `Q8_0` tăng tốc **cả decode** (`5.81 → 17.74 t/s`, 3,05×) **lẫn prefill** (`9.5 → 74.4 t/s`, 7,8×) do giảm băng thông bộ nhớ và tận dụng kernel int8 dot-product; nhưng từ `Q8_0` → `Q4_K_M`, decode gần như đứng yên (`17.74` vs `17.71 t/s`) còn prefill lại chậm đi (`74.4 → 53.1 t/s`) vì chi phí giải nén Q4_K trên 1 nhân CPU ARM lớn hơn lợi ích băng thông cho model nhỏ 0,6B.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**Dự đoán trước khi đo:** Trên 1 nhân CPU đơn luồng, `-np 1` (hoặc `-np 2`) sẽ cho knee cao nhất, còn thêm slot (`-np 2`, `-np 4`) không tăng tổng năng lực tính toán của 1 nhân CPU mà chỉ làm bước decode (ITL) chậm lên theo số request chạy song song.

**Cấu hình đo thật:** Open-loop Poisson (`seed=22`, `n=10` request/mức, `n_predict=16`, `ignore_eos=True`, shared prefix đã warm-up vào mọi slot), chạy `Qwen3-0.6B-Q8_0` trên 1 nhân CPU với `--flash-attn off` (vì trên Neoverse-N1 ở context 3k, `fa=on/auto` chậm hơn `fa=off` ~1,8×: `4.98` vs `9.02 t/s` prefill). SLO đặt trước khi đo: **TTFT p95 ≤ 18.0 s · ITL ≤ 350 ms**.

Một request đứng một mình: `-np 1` đạt TTFT `4.76 s` (`e2e 7.81 s`), `-np 2` đạt `4.89 s` (`e2e 8.12 s`), `cache_n = 2.986`.

| `-np` | Rate (req/s) | p50 TTFT (s) | p95 TTFT (s) | ITL p50 (ms) | ITL p95 (ms) | Achieved (req/s) | Goodput (req/s) | SLO OK |
|---|---|---|---|---|---|---|---|---|
| `1` | 0.025 | 5.03 | 15.81 | 201.6 | 204.1 | 0.025 | 0.025 | 100 % |
| `1` | **0.040** | 5.29 | **17.09** | **199.6** | 203.0 | 0.038 | **0.038** | 100 % |
| `1` | 0.060 | 9.88 | 18.12 | 200.1 | 201.8 | 0.056 | 0.050 | 90 % |
| `1` | 0.085 | 11.19 | 21.48 | 199.9 | 202.1 | 0.073 | **0.058** | 80 % |
| `1` | 0.120 | 18.83 | 27.28 | 200.0 | 203.5 | 0.088 | 0.035 | 40 % |
| `2` | 0.025 | 5.19 | 16.72 | 267.0 | 764.0 | 0.024 | 0.012 | 50 % |
| `2` | **0.040** | 5.55 | **17.80** | **622.0** | 776.1 | 0.038 | **0.008** | 20 % |
| `2` | 0.060 | 7.56 | 18.81 | 713.3 | 791.3 | 0.055 | 0.006 | 10 % |
| `2` | 0.085 | 9.27 | 22.73 | 720.2 | 770.0 | 0.072 | 0.000 | 0 % |
| `2` | 0.120 | 18.87 | 28.61 | 721.3 | 768.5 | 0.087 | 0.000 | 0 % |

- **Knee:** Cả `-np 1` và `-np 2` đều đạt knee theo ngưỡng `p95 TTFT ≤ 18.0 s` tại **`0.04` req/s** (`17.09 s` và `17.80 s`), và đều vượt ngưỡng tại `0.06 req/s` (`18.12 s` và `18.81 s`).
- **Cái giá của việc thêm slot (ITL & Goodput):** Dù có cùng knee TTFT, **`-np 2` thua nặng ở ITL**: khi request trùng nhau trên 1 nhân CPU, `ITL p50` của `-np 2` vọt từ **`200 ms`** (`-np 1`) lên **`267 → 622 → 721 ms`** (`ITL p95 = 764–791 ms > 350 ms` ở mọi mức tải), làm `goodput` tại knee tụt từ `0.038 req/s` xuống `0.008 req/s` (`goodput max` giảm 4,8× từ `0.058` xuống `0.012 req/s`).
- `-np 4`: đã thử chạy nhưng **timeout ngay ở bước warm-up (> 600 s)** khi 4 slot cùng chạy trên 1 nhân CPU (decode tụt xuống `0.15 t/s` = `6,58 s/token`), nên `-np 4` không khả thi trên cấu hình 1 nhân này.

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề và chạy CPU:** Dùng `Qwen3-0.6B` trên ARM Neoverse-N1 (không GPU) thay vì `Qwen3-8B` trên laptop có GPU/NPU, nên thông lượng tuyệt đối thấp hơn (~5–10×) và hiệu ứng quant trên prefill/decode khác với GPU.
- **Khác biệt số luồng giữa Task 1–2 và Task 3–4:** Task 1–2 chạy với 4 luồng mặc định trong lúc VPS có workload nền khác (gây nhiễu lên `A·reuse 0` và `B·reuse 0`). Từ Task 3–4 chúng tôi pin cứng vào 1 nhân CPU (`taskset -c 0 -t 1`) để tránh tranh chấp VPS và tránh overhead đồng bộ luồng (trên 0,6B, `-t 1` decode nhanh gấp 3,2× so với `-t 4`: `17,7` vs `5,5 t/s`).
- **Thay thế BF16 bằng F16 ở Task 3:** CPU ARMv8.2-A không có tập lệnh BF16 nên phải dùng `Qwen3-0.6B-F16` (16-bit) làm base KLD (`8 chunk × 512 token`); tập văn bản KLD nhỏ và 30 câu tiếng Việt chỉ phát hiện được chênh lệch lớn. Cửa 2 (long-context needle) chưa đo.
- **Tham số Sweep ở Task 4:** Dùng `n=10` request mỗi mức (nên p95 có độ phân giải thô), `n_predict=16`, `--flash-attn off`, SLO hiệu chỉnh (`18.0 s / 350 ms`), và chỉ hoàn thành `-np 1, 2` sau khi `-np 4` vượt quá 600 s ngay từ lúc warm-up.
