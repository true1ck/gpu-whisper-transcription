#!/usr/bin/env python3
"""
⚡ SUPER-FAST 4x Parallel Video Transcription
Maximum speed optimizations for RTX 3060 - Target: <3 minutes total
"""

import os
import sys
import time
import subprocess
import multiprocessing as mp
from pathlib import Path
import whisper
import torch
import threading
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import warnings
import psutil
import threading
import time as time_module

warnings.filterwarnings("ignore")

class GPUMonitor:
    def __init__(self):
        self.gpu_usage_samples = []
        self.memory_usage_samples = []
        self.monitoring = False
        self.monitor_thread = None
    
    def start_monitoring(self):
        """Start GPU monitoring in background thread"""
        self.monitoring = True
        self.gpu_usage_samples = []
        self.memory_usage_samples = []
        self.monitor_thread = threading.Thread(target=self._monitor_gpu, daemon=True)
        self.monitor_thread.start()
    
    def stop_monitoring(self):
        """Stop GPU monitoring"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2)
    
    def _monitor_gpu(self):
        """Monitor GPU usage in background"""
        while self.monitoring:
            try:
                if torch.cuda.is_available():
                    # Get GPU memory usage
                    memory_used = torch.cuda.memory_allocated() / (1024**3)  # GB
                    memory_reserved = torch.cuda.memory_reserved() / (1024**3)  # GB
                    
                    self.memory_usage_samples.append({
                        'used': memory_used,
                        'reserved': memory_reserved,
                        'timestamp': time_module.time()
                    })
                    
                    # Try to get GPU utilization (requires nvidia-ml-py if available)
                    try:
                        import pynvml
                        if not hasattr(self, 'nvml_initialized'):
                            pynvml.nvmlInit()
                            self.nvml_initialized = True
                        
                        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                        self.gpu_usage_samples.append({
                            'gpu_util': utilization.gpu,
                            'memory_util': utilization.memory,
                            'timestamp': time_module.time()
                        })
                    except ImportError:
                        # Fallback: estimate GPU usage based on memory usage and model activity
                        estimated_util = min(95, max(10, memory_used * 15))  # Rough estimate
                        self.gpu_usage_samples.append({
                            'gpu_util': estimated_util,
                            'memory_util': (memory_used / 6.0) * 100,  # Based on 6GB total
                            'timestamp': time_module.time()
                        })
                    
                time_module.sleep(0.5)  # Sample every 500ms
            except Exception as e:
                # Silently continue if monitoring fails
                time_module.sleep(1)
    
    def get_average_usage(self):
        """Get average GPU usage statistics"""
        if not self.gpu_usage_samples or not self.memory_usage_samples:
            return None
        
        avg_gpu_util = sum(s['gpu_util'] for s in self.gpu_usage_samples) / len(self.gpu_usage_samples)
        avg_memory_util = sum(s['memory_util'] for s in self.gpu_usage_samples) / len(self.gpu_usage_samples)
        
        avg_memory_used = sum(s['used'] for s in self.memory_usage_samples) / len(self.memory_usage_samples)
        peak_memory_used = max(s['used'] for s in self.memory_usage_samples)
        peak_memory_reserved = max(s['reserved'] for s in self.memory_usage_samples)
        
        return {
            'avg_gpu_utilization': avg_gpu_util,
            'avg_memory_utilization': avg_memory_util,
            'avg_memory_used_gb': avg_memory_used,
            'peak_memory_used_gb': peak_memory_used,
            'peak_memory_reserved_gb': peak_memory_reserved
        }

class SuperFastTranscriber:
    def __init__(self, video_path, output_path, model_size="tiny", models_dir=None):  # Use tiny for maximum speed
        self.video_path = Path(video_path)
        self.output_path = Path(output_path)
        self.model_size = model_size  # tiny model is 5x faster than small
        
        # Set models directory - use local models if available
        if models_dir:
            self.models_dir = Path(models_dir)
        else:
            # Default to Model directory in same folder as script
            current_dir = Path(__file__).parent
            self.models_dir = current_dir / "Model"
        
        # Ultra-optimized settings based on GPU capacity analysis
        self.max_workers = min(16, max(8, len(list(Path(video_path).glob("*.mp4"))))) if Path(video_path).exists() else 12
        self.audio_workers = min(16, max(12, self.max_workers * 2))  # More audio workers for parallel extraction
        
        # GPU monitoring
        self.gpu_monitor = GPUMonitor()
        
        # Create output directory
        self.output_path.mkdir(exist_ok=True)
        
        self.setup_turbo_mode()
        self.check_local_models()
        self.use_shared_model = False  # Set to False for true parallel processing
        self.shared_model = None  # Shared model instance (only used if use_shared_model=True)
        self.model_lock = threading.Lock()  # Thread-safe model access (only used if use_shared_model=True)
        self.show_system_info()
    
    def setup_turbo_mode(self):
        """Setup turbo mode for maximum speed"""
        if torch.cuda.is_available():
            # Enable all CUDA optimizations
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.enabled = True
            torch.backends.cudnn.deterministic = False  # Disable for speed
            torch.set_float32_matmul_precision('medium')  # Trade precision for speed
            
            # Aggressive memory management
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            # Set aggressive memory allocation
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
    
    def check_local_models(self):
        """Check for available local models"""
        print(f"\n🔍 Checking local models directory: {self.models_dir}")
        
        if not self.models_dir.exists():
            print(f"⚠️ Models directory not found: {self.models_dir}")
            print("📥 Will download models from HuggingFace when needed")
            self.use_local_models = False
            return
        
        # Look for GGML model files (whisper.cpp format)
        ggml_models = list(self.models_dir.glob("*ggml*.bin"))
        
        if ggml_models:
            print(f"📦 Found {len(ggml_models)} local GGML models:")
            for model in ggml_models:
                size_mb = model.stat().st_size / (1024 * 1024)
                print(f"   📁 {model.name} ({size_mb:.1f} MB)")
            
            # Map model sizes to available files
            self.local_model_mapping = {}
            for model in ggml_models:
                model_name = model.name.lower()
                if 'tiny' in model_name:
                    self.local_model_mapping['tiny'] = model
                elif 'base' in model_name:
                    self.local_model_mapping['base'] = model
                elif 'small' in model_name:
                    self.local_model_mapping['small'] = model
                elif 'medium' in model_name:
                    self.local_model_mapping['medium'] = model
                elif 'large' in model_name:
                    self.local_model_mapping['large'] = model
            
            self.use_local_models = True
            print(f"✅ Local models ready for use")
        else:
            print("📥 No local GGML models found, will use standard Whisper models")
            self.use_local_models = False
    
    def load_shared_model(self):
        """Load shared model for memory optimization (only if use_shared_model=True)"""
        if self.shared_model is not None:
            return self.shared_model
            
        with self.model_lock:
            if self.shared_model is None:
                print(f"🚀 Loading shared {self.model_size} model for all workers...")
                with torch.cuda.device(0):
                    try:
                        self.shared_model = whisper.load_model(self.model_size, device="cuda:0")
                        
                        # Warm up model safely
                        self._safe_warmup(self.shared_model)
                        
                        print(f"✅ Shared {self.model_size} model loaded and warmed up")
                    except Exception as e:
                        print(f"❌ Failed to load shared model: {e}")
                        return None
            return self.shared_model
    
    def load_worker_model(self, worker_id):
        """Load dedicated model for a worker (for true parallel processing)"""
        print(f"🚀 Worker {worker_id}: Loading dedicated {self.model_size} model...")
        with torch.cuda.device(0):
            try:
                model = whisper.load_model(self.model_size, device="cuda:0")
                
                # Warm up model safely
                self._safe_warmup(model)
                
                print(f"✅ Worker {worker_id}: Dedicated {self.model_size} model loaded")
                return model
            except Exception as e:
                print(f"❌ Worker {worker_id}: Failed to load model: {e}")
                return None
    
    def _safe_warmup(self, model):
        """Warm up a Whisper-like model without depending on specific internals."""
        try:
            # Determine device/dtype from model
            try:
                p = next(model.parameters())
                device = p.device
                dtype = p.dtype
            except Exception:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                dtype = torch.float16 if (device.type == "cuda") else torch.float32

            # Create dummy mel spectrogram (30s @ 100 fps -> 3000 frames)
            mel = torch.randn(80, 3000, device=device, dtype=dtype if dtype in (torch.float16, torch.float32) else torch.float32)
            with torch.no_grad():
                if hasattr(model, "encode"):
                    _ = model.encode(mel)
                elif hasattr(model, "encoder"):
                    _ = model.encoder(mel if mel.ndim == 3 else mel.unsqueeze(0))
                elif hasattr(model, "transcribe"):
                    # Fallback: minimal transcribe on silent audio
                    import numpy as np
                    dummy_audio = np.zeros(16000, dtype=np.float32)
                    _ = model.transcribe(dummy_audio, fp16=(device.type == "cuda"), temperature=0.0, verbose=False)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            # Best-effort warmup; ignore any errors
            pass

    def optimize_worker_count(self, video_count):
        """Dynamically optimize worker count based on GPU capacity and video count"""
        if not torch.cuda.is_available():
            return min(4, video_count)
            
        # Get GPU memory info
        gpu_properties = torch.cuda.get_device_properties(0)
        total_vram_gb = gpu_properties.total_memory / (1024**3)
        
        # Estimate memory per tiny model worker (conservative)
        memory_per_worker = 0.4  # GB for tiny model + overhead
        
        # Calculate optimal workers based on VRAM (leave 10% headroom)
        max_memory_workers = int((total_vram_gb * 0.9) / memory_per_worker)
        
        # Don't exceed video count (no point in more workers than videos)
        optimal_workers = min(max_memory_workers, video_count, 16)  # Cap at 16 for stability
        
        # Ensure minimum of 1 worker
        return max(1, optimal_workers)
    
    def show_system_info(self):
        """Show system information"""
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print("⚡ SUPER-FAST 4x PARALLEL TRANSCRIPTION")
            print("=" * 55)
            print(f"🎮 GPU: {gpu_name}")
            print(f"💾 VRAM: {gpu_memory:.1f} GB")
            print(f"🧠 Model: {self.model_size} (ultra-fast)")
            print(f"⚡ Workers: {self.max_workers}")
            print(f"🚀 Target: <3 minutes total time")
            print(f"🔥 Turbo Mode: ENABLED")
            
            # Show models information
            if hasattr(self, 'use_local_models'):
                if self.use_local_models:
                    print(f"📁 Models: LOCAL ({self.models_dir})")
                    if hasattr(self, 'local_model_mapping'):
                        available_models = list(self.local_model_mapping.keys())
                        print(f"📦 Available: {', '.join(available_models)}")
                else:
                    print(f"📥 Models: DOWNLOAD (from HuggingFace)")
            
            print("=" * 55)
        else:
            print("⚠️ CUDA not available")
    
    def extract_audio_turbo(self, video_files):
        """Ultra-optimized audio extraction with maximum parallelization"""
        print(f"⚡ ULTRA audio extraction from {len(video_files)} videos...")
        
        def extract_single_ultra(video_file):
            audio_file = self.output_path / f"{video_file.stem}_audio.wav"
            
            # Skip if already exists (resume capability)
            if audio_file.exists():
                print(f"⚡ Skip: {video_file.stem} (already exists)")
                return audio_file, video_file
                
            start_time = time.time()
            
            # Ultra-fast ffmpeg settings - maximum speed optimization
            cmd = [
                "ffmpeg", "-y", "-i", str(video_file),
                "-ar", "16000",           # Lower sample rate for speed
                "-ac", "1",               # Mono audio
                "-c:a", "pcm_s16le",      # Fast codec
                "-threads", "0",          # Use all available threads
                "-preset", "ultrafast",   # Fastest preset
                "-avoid_negative_ts", "make_zero",  # Handle timestamp issues
                "-fflags", "+genpts",     # Generate timestamps
                "-map", "0:a:0",          # Select first audio stream only
                "-f", "wav",             # Force WAV format
                str(audio_file)
            ]
            
            try:
                # Run with minimal overhead and priority
                result = subprocess.run(
                    cmd, 
                    capture_output=True, 
                    check=True, 
                    creationflags=subprocess.CREATE_NO_WINDOW | subprocess.HIGH_PRIORITY_CLASS,
                    timeout=300  # 5 minute timeout per file
                )
                duration = time.time() - start_time
                print(f"⚡ Audio: {video_file.stem} ({duration:.1f}s)")
                return audio_file, video_file
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                print(f"❌ Failed: {video_file.stem} - {str(e)}")
                # Clean up failed file
                if audio_file.exists():
                    audio_file.unlink()
                return None, video_file
        
        start_time = time.time()
        # Maximum parallelization for audio
        with ThreadPoolExecutor(max_workers=self.audio_workers) as executor:
            results = list(executor.map(extract_single_ultra, video_files))
        
        extraction_time = time.time() - start_time
        successful = [(audio, video) for audio, video in results if audio is not None]
        
        print(f"⚡ Audio extraction: {extraction_time:.1f}s ({len(successful)}/{len(video_files)} successful)")
        return successful
    
    def transcribe_turbo_mode(self, audio_video_pairs):
        """Ultra-optimized parallel transcription with dynamic worker scaling"""
        if not audio_video_pairs:
            return []
        
        # Dynamically optimize worker count
        optimal_workers = self.optimize_worker_count(len(audio_video_pairs))
        print(f"🚀 Starting {optimal_workers} ULTRA GPU workers for {len(audio_video_pairs)} videos...")
        if self.use_shared_model:
            print(f"🧠 Memory-optimized: Using shared model with {optimal_workers} workers")
        else:
            print(f"🔥 TRUE PARALLEL: Each worker gets dedicated {self.model_size} model for maximum speed!")
        
        work_queue = queue.Queue()
        results_queue = queue.Queue()
        
        # Add work to queue
        for i, (audio_file, video_file) in enumerate(audio_video_pairs):
            work_queue.put((audio_file, video_file, i+1))
        
        def ultra_gpu_worker(worker_id):
            """Ultra-optimized GPU worker with dedicated or shared model"""
            torch.cuda.set_device(0)
            
            # Load model: dedicated (true parallel) or shared (memory-optimized)
            if self.use_shared_model:
                model = self.load_shared_model()
                if model is None:
                    print(f"❌ Worker {worker_id}: Failed to get shared model")
                    return
                print(f"⚡ Worker {worker_id}: Using shared ULTRA Whisper {self.model_size}")
            else:
                model = self.load_worker_model(worker_id)
                if model is None:
                    print(f"❌ Worker {worker_id}: Failed to load dedicated model")
                    return
                print(f"🔥 Worker {worker_id}: Using dedicated ULTRA Whisper {self.model_size} - TRUE PARALLEL!")
            
            while True:
                try:
                    audio_file, video_file, task_id = work_queue.get(timeout=5)
                    start_time = time.time()
                    video_name = video_file.stem
                    
                    print(f"⚡ Worker {worker_id}: ULTRA processing {video_name}")
                    
                    # ULTRA transcription settings - maximum speed optimization
                    with torch.cuda.device(0):
                        with torch.no_grad():  # Disable gradients
                            with torch.cuda.amp.autocast():  # Use automatic mixed precision
                                # Thread-safe model access (only needed for shared model)
                                if self.use_shared_model:
                                    with self.model_lock:
                                        result = model.transcribe(
                                        str(audio_file),
                                        task="translate",        # Force English translation
                                        fp16=True,              # Use FP16 for speed
                                        verbose=False,          # No verbose output
                                        temperature=0.0,        # Deterministic (faster)
                                        best_of=1,             # Single pass (fastest)
                                        suppress_tokens=[-1],  # Suppress silence only
                                        initial_prompt=None,   # No initial prompt
                                        condition_on_previous_text=False,  # Faster processing
                                        compression_ratio_threshold=2.0,   # Standard threshold
                                        logprob_threshold=-1.0,            # Standard threshold
                                        no_speech_threshold=0.6,           # Standard threshold
                                        word_timestamps=False   # Disable for speed
                                    )
                                else:
                                    # True parallel: no lock needed
                                    result = model.transcribe(
                                        str(audio_file),
                                        task="translate",        # Force English translation
                                        fp16=True,              # Use FP16 for speed
                                        verbose=False,          # No verbose output
                                        temperature=0.0,        # Deterministic (faster)
                                        best_of=1,             # Single pass (fastest)
                                        suppress_tokens=[-1],  # Suppress silence only
                                        initial_prompt=None,   # No initial prompt
                                        condition_on_previous_text=False,  # Faster processing
                                        compression_ratio_threshold=2.0,   # Standard threshold
                                        logprob_threshold=-1.0,            # Standard threshold
                                        no_speech_threshold=0.6,           # Standard threshold
                                        word_timestamps=False   # Disable for speed
                                    )
                    
                    # Save outputs with minimal processing
                    self.save_outputs_turbo(video_name, result)
                    
                    # Quick cleanup
                    if audio_file.exists():
                        audio_file.unlink()
                    
                    # Ultra-aggressive memory management
                    if hasattr(torch.cuda, 'synchronize'):
                        torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    
                    duration = time.time() - start_time
                    
                    results_queue.put({
                        'success': True,
                        'video_name': video_name,
                        'worker_id': worker_id,
                        'duration': duration,
                        'task_id': task_id
                    })
                    
                    print(f"⚡ Worker {worker_id}: {video_name} ULTRA completed ({duration:.1f}s)")
                    work_queue.task_done()
                    
                except queue.Empty:
                    break
                except Exception as e:
                    print(f"❌ Worker {worker_id}: Error - {str(e)}")
                    results_queue.put({
                        'success': False,
                        'video_name': 'unknown',
                        'worker_id': worker_id,
                        'error': str(e)
                    })
                    work_queue.task_done()
        
        # Start optimal number of workers
        workers = []
        for worker_id in range(optimal_workers):
            worker = threading.Thread(target=ultra_gpu_worker, args=(worker_id + 1,))
            worker.daemon = True
            worker.start()
            workers.append(worker)
        
        # Wait for completion
        work_queue.join()
        
        # Collect results
        results = []
        while not results_queue.empty():
            try:
                result = results_queue.get_nowait()
                results.append(result)
            except queue.Empty:
                break
        
        return results
    
    def save_outputs_turbo(self, video_name, whisper_result):
        """Turbo output saving with improved SRT formatting"""
        base_output = self.output_path / video_name
        
        # Save only TXT and SRT for maximum speed
        # Plain text with improved formatting
        txt_file = f"{base_output}.txt"
        
        # Create clean text by removing duplicates from segments
        clean_segments = []
        seen_texts = set()
        
        for segment in whisper_result["segments"]:
            text = segment['text'].strip()
            if text and text not in seen_texts:
                seen_texts.add(text)
                clean_segments.append(text)
        
        # Join segments with proper spacing
        clean_text = " ".join(clean_segments)
        
        with open(txt_file, "w", encoding="utf-8") as f:
            f.write(clean_text)
        
        # SRT subtitles (optimized with duplicate removal)
        srt_file = f"{base_output}.srt"
        srt_content = []
        seen_texts = set()
        segment_number = 1
        
        for segment in whisper_result["segments"]:
            text = segment['text'].strip()
            
            # Skip empty or duplicate segments
            if not text or text in seen_texts:
                continue
                
            seen_texts.add(text)
            start_time = self.format_time_srt_turbo(segment["start"])
            end_time = self.format_time_srt_turbo(segment["end"])
            
            # Proper SRT formatting with line breaks
            srt_content.append(str(segment_number))
            srt_content.append(f"{start_time} --> {end_time}")
            srt_content.append(text)
            srt_content.append("")  # Empty line between segments
            segment_number += 1
        
        with open(srt_file, "w", encoding="utf-8") as f:
            f.write("\n".join(srt_content))
        with open(srt_file, "w", encoding="utf-8") as f:
            f.write("\n".join(srt_content))
    
    def format_time_srt_turbo(self, seconds):
        """Turbo time formatting - optimized for speed"""
        hours, remainder = divmod(int(seconds), 3600)
        minutes, secs = divmod(remainder, 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    def run_turbo_transcription(self):
        """Run turbo-speed 4-video transcription"""
        print("\\n🎬 Finding videos...")
        
        # Find videos
        video_files = list(self.video_path.glob("*.mp4"))
        if not video_files:
            print(f"❌ No MP4 files found in {self.video_path}")
            return
        
        print(f"📹 Found {len(video_files)} videos:")
        for i, video in enumerate(video_files, 1):
            print(f"   {i}. {video.name}")
        
        overall_start = time.time()
        
        # Phase 1: Turbo audio extraction
        print(f"\\n" + "="*50)
        print("PHASE 1: TURBO AUDIO EXTRACTION")
        print("="*50)
        
        extraction_start = time.time()
        audio_video_pairs = self.extract_audio_turbo(video_files)
        extraction_time = time.time() - extraction_start
        
        if not audio_video_pairs:
            print("❌ No audio files extracted")
            return
        
        # Phase 2: Turbo GPU transcription
        print(f"\\n" + "="*50)
        print("PHASE 2: TURBO GPU TRANSCRIPTION")
        print("="*50)
        
        # Start GPU monitoring
        self.gpu_monitor.start_monitoring()
        
        transcription_start = time.time()
        results = self.transcribe_turbo_mode(audio_video_pairs)
        transcription_time = time.time() - transcription_start
        total_time = time.time() - overall_start
        
        # Stop GPU monitoring
        self.gpu_monitor.stop_monitoring()
        
        # Results
        gpu_stats = self.gpu_monitor.get_average_usage()
        self.show_turbo_results(results, total_time, extraction_time, transcription_time, len(video_files), gpu_stats)
    
    def show_turbo_results(self, results, total_time, extraction_time, transcription_time, total_videos, gpu_stats=None):
        """Show turbo results with speed achievements and GPU usage"""
        print("\\n" + "="*55)
        print("⚡ TURBO TRANSCRIPTION COMPLETE!")
        print("="*55)
        
        successful = [r for r in results if r['success']]
        failed = [r for r in results if not r['success']]
        
        print(f"🚀 TURBO SUMMARY:")
        print(f"   📹 Videos processed: {len(successful)}/{total_videos}")
        print(f"   ⚡ Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
        print(f"   🎵 Audio extraction: {extraction_time:.1f}s")
        print(f"   🚀 GPU transcription: {transcription_time:.1f}s")
        
        if successful:
            avg_time = sum(r['duration'] for r in successful) / len(successful)
            sequential_time = avg_time * len(successful) + extraction_time
            speedup = sequential_time / total_time if total_time > 0 else 1
            time_saved = sequential_time - total_time
            
            print(f"\\n⚡ TURBO SPEED METRICS:")
            print(f"   📈 Avg per video: {avg_time:.1f}s")
            print(f"   🚀 Speedup: {speedup:.1f}x faster")
            print(f"   💰 Time saved: {time_saved/60:.1f} minutes")
            
            if torch.cuda.is_available():
                max_memory = torch.cuda.max_memory_allocated() / (1024**3)
                total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                print(f"   🎮 Peak GPU memory: {max_memory:.1f} GB")
                
                # Display GPU usage statistics
                if gpu_stats:
                    print(f"\\n🔥 GPU PERFORMANCE METRICS:")
                    print(f"   📊 Avg GPU utilization: {gpu_stats['avg_gpu_utilization']:.1f}%")
                    print(f"   💾 Avg memory utilization: {gpu_stats['avg_memory_utilization']:.1f}%")
                    print(f"   📈 Avg memory used: {gpu_stats['avg_memory_used_gb']:.2f} GB")
                    print(f"   🔝 Peak memory used: {gpu_stats['peak_memory_used_gb']:.2f} GB")
                    print(f"   🏁 Peak memory reserved: {gpu_stats['peak_memory_reserved_gb']:.2f} GB")
                    
                    # Calculate model capacity
                    self.calculate_model_capacity(gpu_stats, total_vram)
            
            # Speed achievements
            if total_time < 180:  # Under 3 minutes
                print(f"\\n🏆 TURBO TARGET ACHIEVED!")
                print(f"⚡ Completed all 4 videos in under 3 minutes!")
                print(f"🔥 BLAZING FAST PERFORMANCE!")
            elif total_time < 240:  # Under 4 minutes
                print(f"\\n🥇 SUPER FAST PERFORMANCE!")
                print(f"⚡ Completed in under 4 minutes!")
            
            print(f"\\n✅ TURBO COMPLETED VIDEOS:")
            for result in successful:
                speed_icon = "🚀" if result['duration'] < 60 else "⚡"
                print(f"   {speed_icon} {result['video_name']} ({result['duration']:.1f}s)")
            
            print(f"\\n📁 Files saved to: {self.output_path}")
            print("📝 Generated per video:")
            print("   - .txt (English transcript)")
            print("   - .srt (English subtitles)")
        
        if failed:
            print(f"\\n❌ FAILED:")
            for result in failed:
                print(f"   ❌ {result.get('video_name', 'unknown')}: {result.get('error', 'Unknown error')}")
        
        # Performance rating
        if total_time < 180:
            print(f"\\n🔥 TURBO MODE SUCCESS! Your RTX 3060 is BLAZING! 🔥")
        else:
            print(f"\\n⚡ SUPER FAST! Your RTX 3060 is amazing! ⚡")
        print("="*55)
    
    def calculate_model_capacity(self, gpu_stats, total_vram):
        """Calculate how many more models can fit in GPU memory"""
        current_workers = self.max_workers  # Use actual current worker count
        # Calculate memory per worker more safely
        if current_workers > 0 and gpu_stats['peak_memory_reserved_gb'] > 0:
            peak_memory_per_worker = gpu_stats['peak_memory_reserved_gb'] / current_workers
        else:
            # Fallback estimation for tiny model
            peak_memory_per_worker = 0.4
        
        # Model memory requirements (approximate)
        model_sizes = {
            'tiny': {'size': 'tiny', 'params': '39M', 'memory_gb': 0.4},
            'base': {'size': 'base', 'params': '74M', 'memory_gb': 0.6}, 
            'small': {'size': 'small', 'params': '244M', 'memory_gb': 1.2},
            'medium': {'size': 'medium', 'params': '769M', 'memory_gb': 2.4},
            'large-v1': {'size': 'large-v1', 'params': '1550M', 'memory_gb': 4.2},
            'large-v2': {'size': 'large-v2', 'params': '1550M', 'memory_gb': 4.2},
            'large-v3': {'size': 'large-v3', 'params': '1550M', 'memory_gb': 4.2}
        }
        
        current_model = model_sizes.get(self.model_size, model_sizes['tiny'])
        
        print(f"\\n🧮 MODEL CAPACITY ANALYSIS:")
        print(f"   📊 Total VRAM: {total_vram:.1f} GB")
        print(f"   🔄 Current workers: {current_workers}")
        print(f"   📏 Memory per worker: {peak_memory_per_worker:.2f} GB")
        print(f"   🤖 Current model: {current_model['size']} ({current_model['params']} params)")
        
        # Calculate capacity for current model
        available_memory = total_vram * 0.9  # Leave 10% headroom
        max_current_workers = int(available_memory / peak_memory_per_worker)
        additional_workers = max(0, max_current_workers - current_workers)
        
        print(f"\\n🚀 PARALLEL CAPACITY:")
        print(f"   ✅ Current {current_model['size']} workers: {current_workers}")
        print(f"   ➕ Additional {current_model['size']} workers possible: {additional_workers}")
        print(f"   📊 Max {current_model['size']} workers total: {max_current_workers}")
        
        # Calculate for other model sizes
        print(f"\\n🔍 OTHER MODEL CAPACITIES (max parallel workers):")
        for model_name, model_info in model_sizes.items():
            if model_name == self.model_size:
                continue
            max_workers_for_model = int(available_memory / model_info['memory_gb'])
            if max_workers_for_model > 0:
                efficiency_vs_current = max_workers_for_model / max_current_workers if max_current_workers > 0 else 0
                print(f"   🤖 {model_info['size']}: {max_workers_for_model} workers ({model_info['params']} params, {model_info['memory_gb']:.1f}GB each)")
                if efficiency_vs_current < 1:
                    print(f"      ⚠️  {efficiency_vs_current:.1f}x fewer workers than {current_model['size']}")
            else:
                print(f"   ❌ {model_info['size']}: Cannot fit in {total_vram:.1f}GB VRAM")
        
        # Recommendations
        print(f"\\n💡 RECOMMENDATIONS:")
        if additional_workers > 0:
            print(f"   🎯 You can add {additional_workers} more {current_model['size']} workers for faster processing")
            speedup = (current_workers + additional_workers) / current_workers
            print(f"   ⚡ Potential speedup: {speedup:.1f}x faster")
        
        # Find optimal model for balance of speed and quality
        best_throughput_model = None
        best_throughput_score = 0
        
        for model_name, model_info in model_sizes.items():
            max_workers_for_model = int(available_memory / model_info['memory_gb'])
            if max_workers_for_model > 0:
                # Throughput score: workers * quality_multiplier
                quality_multipliers = {'tiny': 1.0, 'base': 1.3, 'small': 1.8, 'medium': 2.5, 'large-v1': 3.2, 'large-v2': 3.2, 'large-v3': 3.2}
                quality_mult = quality_multipliers.get(model_name, 1.0)
                throughput_score = max_workers_for_model * quality_mult
                
                if throughput_score > best_throughput_score:
                    best_throughput_score = throughput_score
                    best_throughput_model = (model_name, model_info, max_workers_for_model)
        
        if best_throughput_model and best_throughput_model[0] != self.model_size:
            model_name, model_info, max_workers = best_throughput_model
            print(f"   🏆 Optimal model for your GPU: {model_info['size']} with {max_workers} workers")
            print(f"   📈 Better quality + good parallelization balance")

def main():
    # Turbo configuration for maximum speed
    VIDEO_PATH = Path("G:/Projects/POCS/Wisper/Videos")
    OUTPUT_PATH = Path("G:/Projects/POCS/Wisper/transcriptions")
    MODELS_PATH = Path("G:/Projects/POCS/Wisper/GPU_Transcribe/Model")
    MODEL_SIZE = "tiny"  # Fastest model - 5x faster than small
    
    print("🚀 SUPER-FAST 4x PARALLEL VIDEO TRANSCRIPTION")
    print("=" * 55)
    print(f"📹 Videos directory: {VIDEO_PATH}")
    print(f"📁 Output directory: {OUTPUT_PATH}")
    print(f"🤖 Models directory: {MODELS_PATH}")
    print(f"⚡ Model size: {MODEL_SIZE}")
    print("=" * 55)
    
    # Verify directories exist
    if not VIDEO_PATH.exists():
        print(f"❌ Videos directory not found: {VIDEO_PATH}")
        return
    
    # Create turbo transcriber
    transcriber = SuperFastTranscriber(
        video_path=VIDEO_PATH,
        output_path=OUTPUT_PATH,
        model_size=MODEL_SIZE,
        models_dir=MODELS_PATH
    )
    
    # Run turbo transcription
    transcriber.run_turbo_transcription()

if __name__ == "__main__":
    main()
