### 1. Five Dynamic-Scene Benchmark (320x192, 5s = 120 frames, 2-step, Snapdragon 8 Gen 2 OpenCL)

| Scene | Resolution | Frames (24fps) | INT8 Time | INT4 Time | Speedup |
|---|---|---:|---:|---:|---:|
| `01_sports_basketball` | 320x192 (0.061 MP) | 120 (5.0s) | 698.6s (11.6m) | 590.8s (9.8m) | 1.18x |
| `02_sports_surfing` | 320x192 (0.061 MP) | 120 (5.0s) | 691.0s (11.5m) | 576.3s (9.6m) | 1.20x |
| `03_driving_mountain` | 320x192 (0.061 MP) | 120 (5.0s) | 692.7s (11.5m) | 578.2s (9.6m) | 1.20x |
| `04_nature_waterfall` | 320x192 (0.061 MP) | 120 (5.0s) | 698.0s (11.6m) | 580.1s (9.7m) | 1.20x |
| `05_city_cyberpunk_rain` | 320x192 (0.061 MP) | 120 (5.0s) | 695.0s (11.6m) | 580.7s (9.7m) | 1.20x |

### 2. Multi-Resolution Scaling (Red Sports Car, 2s = 48 frames, 2-step, Snapdragon 8 Gen 2 OpenCL)

| Preset | Resolution | Megapixels | Frames | INT8 Time | INT4 Time |
|---|---|---:|---:|---:|---:|
| `res_256x160_2s` | 256x160 | 0.041 MP | 48 (2.0s) | 340.0s (5.7m) | 243.3s (4.1m) |
| `res_320x192_2s` | 320x192 | 0.061 MP | 48 (2.0s) | 399.5s (6.7m) | 293.4s (4.9m) |
| `res_416x256_2s` | 416x256 | 0.106 MP | 48 (2.0s) | 527.0s (8.8m) | 413.6s (6.9m) |
