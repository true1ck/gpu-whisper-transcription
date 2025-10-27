# GPU Whisper Transcription - Ultra Fast Parallel Processing 🚀

High-performance parallel video transcription using OpenAI Whisper on GPU with true multi-model parallel processing.

## Features ✨

- **🔥 True Parallel Processing**: Each worker loads a dedicated Whisper model for maximum GPU utilization
- **⚡ Ultra-Fast Performance**: Optimized for speed with aggressive settings and CUDA optimizations  
- **🎮 GPU Optimized**: Designed for RTX 3060 with dynamic worker scaling based on VRAM
- **📹 Batch Processing**: Process multiple videos simultaneously
- **🌍 Multi-Language Support**: Automatic language detection and translation to English
- **💾 Memory Efficient**: Smart memory management and cleanup
- **📊 Performance Monitoring**: GPU usage tracking and detailed metrics

## Requirements 📋

- **Python 3.8+**
- **CUDA-capable GPU** (Tested on RTX 3060)
- **FFmpeg** (for audio extraction)
- **Required Python packages:**
  ```bash
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
  pip install openai-whisper
  pip install psutil
  ```

## Scripts 📂

### 1. `ultra_fast_optimized.py` - **RECOMMENDED**
- **True parallel processing** with dedicated models per worker
- **Target**: <2 minutes for multiple videos
- **Memory optimized** with dynamic worker scaling
- **Best performance** for RTX 3060

### 2. `super_fast_4x.py` - **ADVANCED**
- **Configurable parallel modes** (shared vs dedicated models)
- **Detailed GPU monitoring** and capacity analysis
- **Advanced performance metrics**
- **Target**: <3 minutes for 4 videos

## Quick Start 🚀

1. **Setup your directories:**
   ```
   G:/Projects/POCS/Wisper/
   ├── Videos/              # Input MP4 files
   ├── transcriptions/      # Output files
   └── GPU_Transcribe/      # Scripts location
       └── Model/           # Optional: Local Whisper models
   ```

2. **Place your MP4 videos** in the `Videos/` directory

3. **Run the ultra-fast transcription:**
   ```bash
   python ultra_fast_optimized.py
   ```

## Configuration ⚙️

### Default Settings (Edit in script):
```python
VIDEO_PATH = Path("G:/Projects/POCS/Wisper/Videos")
OUTPUT_PATH = Path("G:/Projects/POCS/Wisper/transcriptions")
MODELS_PATH = Path("G:/Projects/POCS/Wisper/GPU_Transcribe/Model")
MODEL_SIZE = "tiny"  # fastest model
```

### Worker Configuration:
- **Dynamic scaling** based on GPU memory and video count
- **RTX 3060 (6GB)**: Supports up to 16 tiny model workers
- **Memory per worker**: ~0.35GB for tiny model

## Output Files 📄

For each video, generates:
- **`.txt`** - Plain English transcript
- **`.srt`** - English subtitles with timestamps

## Performance 📊

### Tested on RTX 3060:
- **6 videos processed simultaneously**
- **~3-4 minutes total time** for 6 videos
- **True parallel processing** - no sequential bottlenecks
- **Automatic language detection** (Hindi, English, Japanese, etc.)

### Speed Optimizations:
- **Tiny model** for maximum speed (5x faster than small)
- **FP16 precision** for GPU acceleration
- **Aggressive transcription settings** for speed over accuracy
- **Parallel audio extraction** with ultra-fast FFmpeg settings
- **Memory cleanup** after each transcription

## GPU Memory Management 🎮

The scripts automatically:
- **Detect available VRAM**
- **Calculate optimal worker count**
- **Provide capacity analysis** for different model sizes
- **Clean up GPU memory** between tasks

## Troubleshooting 🔧

### Common Issues:
1. **CUDA not available**: Install CUDA-compatible PyTorch
2. **Out of memory**: Reduce worker count or use smaller model
3. **FFmpeg not found**: Install FFmpeg and add to PATH
4. **Slow performance**: Check GPU utilization and cooling

### Performance Tips:
- Use **tiny model** for maximum speed
- Ensure **adequate cooling** for sustained GPU load
- Close other GPU applications during transcription
- Use **SSD storage** for faster file I/O

## Technical Details 🔧

### Architecture:
- **Threading-based parallelism** for I/O operations
- **Dedicated CUDA streams** per worker
- **Queue-based task distribution**
- **Memory-optimized tensor operations**

### CUDA Optimizations:
- `torch.backends.cudnn.benchmark = True`
- `torch.cuda.amp.autocast()` for mixed precision
- Aggressive memory allocation settings
- Synchronous GPU operations for stability

## Contributing 🤝

Feel free to:
- Report issues or bugs
- Suggest performance improvements
- Add support for other GPU models
- Improve memory efficiency

## License 📜

This project is open source. Use responsibly and respect OpenAI's Whisper usage terms.

---

**⚡ Built for speed. Optimized for RTX 3060. Scales with your GPU. ⚡**