# Capacity comparison 20261214T122120Z_8094e29c

2026-12-14T12:21:20.984517+00:00 (UTC)

TX and RX are single elapsed wall-clock measurements using time.perf_counter(). TX times embed(cover, message). RX times extract() after an in-memory PNG encode/decode and includes CRC32 verification. Payload generation, the PNG round trip, quality metrics and evidence I/O are outside the timed intervals.

Repeat the fixed ASCII project paragraph and slice it to the requested byte count. 1 KB = 1,024 bytes.

The original project specifies 40 dB PSNR and 10 s for each processing-time reference. SSIM 0.95 is a proposed similarity benchmark. MSE is the mean squared difference across all RGB channel values, and PSNR uses the same MSE and an 8-bit peak value of 255. The MSE reference is 255² / 10^(PSNR reference / 10).

The CSV records requested sizes, actual embedded sizes and reasons for skipped or failed trials. Recovery rate uses all non-skipped trials as its denominator. Figures show successful trials and leave gaps at skipped or failed sizes. The white-background figures preserve the references and X scale selected at run time. Files ending in _auto_zoom show Auto Zoom View. Other figures show Full Reference View. Input PNGs preserve the decoded RGB pixels. Stego examples use the first successful synthetic payload for each image. settings.json maps the image IDs to their filenames.

The engine requires a nonempty message. SSIM is unavailable if either image dimension is below three pixels. Identical images have infinite PSNR. Logarithmic figures omit nonpositive coordinates. Timings are individual measurements on this machine.
