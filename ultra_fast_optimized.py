#!/usr/bin/env python3
"""
🚀 ULTRA-FAST OPTIMIZED Video Transcription
Maximum speed optimizations for RTX 3060 - Target: <2 minutes total
All optimizations applied: Dynamic workers, shared model, ultra-fast settings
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

class UltraFastTranscriber:
    def __init__(self, video_path, output_path, model_size="tiny", models_dir=None):
        self.video_path = Path(video_path)
        self.output_path = Path(output_path)
        self.model_size = model_size
        
        # Set models directory
        if models_dir:
            self.models_dir = Path(models_dir)
        else:
            current_dir = Path(__file__).parent
            self.models_dir = current_dir / "Model"
        
        # Count videos for dynamic optimization
        video_count = len(list(self.video_path.glob("*.mp4"))) if self.video_path.exists() else 0
        
        # Ultra-optimized settings with dynamic scaling
        self.max_workers = self.optimize_worker_count(video_count)
        self.audio_workers = min(16, max(12, video_count * 2))
        
        # TRUE PARALLEL: Each worker gets its own model
        self.use_shared_model = False  # Set to False for true parallel processing
        self.shared_model = None
        self.model_lock = threading.Lock()
        
        # Create output directory
        self.output_path.mkdir(exist_ok=True)
        
        self.setup_ultra_mode()
        self.show_system_info()
    
    def optimize_worker_count(self, video_count):
        """Dynamically optimize worker count based on GPU capacity and video count"""
        if not torch.cuda.is_available():
            return min(4, video_count)
            
        # Get GPU memory info
        gpu_properties = torch.cuda.get_device_properties(0)
        total_vram_gb = gpu_properties.total_memory / (1024**3)
        
        # Conservative memory estimate per tiny model worker
        memory_per_worker = 0.35  # GB for tiny model + overhead (optimized)
        
        # Calculate optimal workers based on VRAM (leave 15% headroom)
        max_memory_workers = int((total_vram_gb * 0.85) / memory_per_worker)
        
        # Don't exceed video count, cap at 16 for stability
        optimal_workers = min(max_memory_workers, video_count, 16)
        
        return max(1, optimal_workers)
    
    def setup_ultra_mode(self):
        """Setup ultra mode for maximum speed"""
        if torch.cuda.is_available():
            # Enable all CUDA optimizations
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.enabled = True
            torch.backends.cudnn.deterministic = False
            torch.set_float32_matmul_precision('medium')
            
            # Ultra-aggressive memory management
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            # Optimized memory allocation
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:64'
    
    def load_shared_model(self):
        """Load shared model for memory optimization (only if use_shared_model=True)"""
        if self.shared_model is not None:
            return self.shared_model
            
        with self.model_lock:
            if self.shared_model is None:
                print(f"🚀 Loading shared {self.model_size} model...")
                with torch.cuda.device(0):
                    try:
                        self.shared_model = whisper.load_model(self.model_size, device="cuda:0")
                        
                        # Warm up model safely
                        self._safe_warmup(self.shared_model)
                        
                        print(f"✅ Shared {self.model_size} model ready")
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
        """Warm up a Whisper-like model without relying on specific internals."""
        try:
            try:
                p = next(model.parameters())
                device = p.device
                dtype = p.dtype
            except Exception:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                dtype = torch.float16 if (device.type == "cuda") else torch.float32

            mel = torch.randn(80, 3000, device=device, dtype=dtype if dtype in (torch.float16, torch.float32) else torch.float32)
            with torch.no_grad():
                if hasattr(model, "encode"):
                    _ = model.encode(mel)
                elif hasattr(model, "encoder"):
                    _ = model.encoder(mel if mel.ndim == 3 else mel.unsqueeze(0))
                elif hasattr(model, "transcribe"):
                    import numpy as np
                    dummy_audio = np.zeros(16000, dtype=np.float32)
                    _ = model.transcribe(dummy_audio, fp16=(device.type == "cuda"), temperature=0.0, verbose=False)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass

    def show_system_info(self):
        """Show system information"""
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print("🚀 ULTRA-FAST OPTIMIZED TRANSCRIPTION")
            print("=" * 55)
            print(f"🎮 GPU: {gpu_name}")
            print(f"💾 VRAM: {gpu_memory:.1f} GB")
            print(f"🧠 Model: {self.model_size} (ultra-optimized)")
            print(f"⚡ Workers: {self.max_workers} (dynamic)")
            print(f"🔥 Ultra Mode: ENABLED")
            print(f"🚀 Parallel Mode: {'SHARED MODEL' if self.use_shared_model else 'DEDICATED MODELS (TRUE PARALLEL)'}")
            print(f"📁 Models: {self.models_dir}")
            print("=" * 55)
        else:
            print("⚠️ CUDA not available")
    
    def extract_audio_ultra(self, video_files):
        """Ultra-optimized audio extraction"""
        print(f"⚡ ULTRA audio extraction from {len(video_files)} videos...")
        
        def extract_single_ultra(video_file):
            audio_file = self.output_path / f"{video_file.stem}_audio.wav"
            
            # Skip if already exists
            if audio_file.exists():
                print(f"⚡ Skip: {video_file.stem} (exists)")
                return audio_file, video_file
                
            start_time = time.time()
            
            # Ultra-fast ffmpeg settings
            cmd = [
                "ffmpeg", "-y", "-i", str(video_file),
                "-ar", "16000",           # 16kHz sample rate
                "-ac", "1",               # Mono
                "-c:a", "pcm_s16le",      # Fast codec
                "-threads", "0",          # All threads
                "-preset", "ultrafast",   # Fastest
                "-avoid_negative_ts", "make_zero",
                "-fflags", "+genpts",
                "-map", "0:a:0",          # First audio only
                "-f", "wav",
                str(audio_file)
            ]
            
            try:
                subprocess.run(
                    cmd, 
                    capture_output=True, 
                    check=True, 
                    creationflags=subprocess.CREATE_NO_WINDOW | subprocess.HIGH_PRIORITY_CLASS,
                    timeout=300
                )
                duration = time.time() - start_time
                print(f"⚡ Audio: {video_file.stem} ({duration:.1f}s)")
                return audio_file, video_file
            except Exception as e:
                print(f"❌ Failed: {video_file.stem}")
                if audio_file.exists():
                    audio_file.unlink()
                return None, video_file
        
        start_time = time.time()
        with ThreadPoolExecutor(max_workers=self.audio_workers) as executor:
            results = list(executor.map(extract_single_ultra, video_files))
        
        extraction_time = time.time() - start_time
        successful = [(audio, video) for audio, video in results if audio is not None]
        
        print(f"⚡ Audio extraction: {extraction_time:.1f}s ({len(successful)}/{len(video_files)} ok)")
        return successful
    
    def transcribe_ultra_mode(self, audio_video_pairs):
        """Ultra-optimized parallel transcription"""
        if not audio_video_pairs:
            return []
        
        optimal_workers = min(self.max_workers, len(audio_video_pairs))
        print(f"🚀 Starting {optimal_workers} ULTRA workers for {len(audio_video_pairs)} videos...")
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
            """Ultra-optimized GPU worker"""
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
                    
                    print(f"🚀 Worker {worker_id}: {video_name}")
                    
                    # ULTRA transcription settings - maximum speed
                    with torch.cuda.device(0):
                        with torch.no_grad():
                            with torch.cuda.amp.autocast():
                                # Thread-safe model access (only needed for shared model)
                                if self.use_shared_model:
                                    with self.model_lock:
                                        result = model.transcribe(
                                            str(audio_file),
                                            task="translate",
                                            fp16=True,
                                            verbose=False,
                                            temperature=0.0,
                                            best_of=1,
                                            suppress_tokens=[-1],
                                            initial_prompt=None,
                                            condition_on_previous_text=False,
                                            compression_ratio_threshold=2.0,
                                            logprob_threshold=-1.0,
                                            no_speech_threshold=0.6,
                                            word_timestamps=False
                                        )
                                else:
                                    # True parallel: no lock needed
                                    result = model.transcribe(
                                        str(audio_file),
                                        task="translate",
                                        fp16=True,
                                        verbose=False,
                                        temperature=0.0,
                                        best_of=1,
                                        suppress_tokens=[-1],
                                        initial_prompt=None,
                                        condition_on_previous_text=False,
                                        compression_ratio_threshold=2.0,
                                        logprob_threshold=-1.0,
                                        no_speech_threshold=0.6,
                                        word_timestamps=False
                                    )
                    
                    # Save outputs
                    self.save_outputs_ultra(video_name, result)
                    
                    # Cleanup
                    if audio_file.exists():
                        audio_file.unlink()
                    
                    # Memory cleanup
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
                    
                    print(f"✅ Worker {worker_id}: {video_name} ({duration:.1f}s)")
                    work_queue.task_done()
                    
                except queue.Empty:
                    break
                except Exception as e:
                    print(f"❌ Worker {worker_id}: {str(e)}")
                    results_queue.put({
                        'success': False,
                        'worker_id': worker_id,
                        'error': str(e)
                    })
                    work_queue.task_done()
        
        # Start workers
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
    
    def save_outputs_ultra(self, video_name, whisper_result):
        """Ultra-fast output saving with improved SRT formatting"""
        base_output = self.output_path / video_name
        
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
            start = self.format_time_ultra(segment["start"])
            end = self.format_time_ultra(segment["end"])
            
            # Proper SRT formatting with line breaks
            srt_content.append(str(segment_number))
            srt_content.append(f"{start} --> {end}")
            srt_content.append(text)
            srt_content.append("")  # Empty line between segments
            segment_number += 1
        
        with open(srt_file, "w", encoding="utf-8") as f:
            f.write("\n".join(srt_content))
    
    def format_time_ultra(self, seconds):
        """Ultra-fast time formatting"""
        hours, remainder = divmod(int(seconds), 3600)
        minutes, secs = divmod(remainder, 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    def run_ultra_transcription(self):
        """Run ultra-speed transcription"""
        print("\\n🎬 Finding videos...")
        
        # Find videos
        video_files = list(self.video_path.glob("*.mp4"))
        if not video_files:
            print(f"❌ No MP4 files in {self.video_path}")
            return
        
        print(f"📹 Found {len(video_files)} videos")
        for i, video in enumerate(video_files, 1):
            print(f"   {i}. {video.name}")
        
        overall_start = time.time()
        
        # Phase 1: Ultra audio extraction
        print(f"\\n" + "="*50)
        print("PHASE 1: ULTRA AUDIO EXTRACTION")
        print("="*50)
        
        extraction_start = time.time()
        audio_video_pairs = self.extract_audio_ultra(video_files)
        extraction_time = time.time() - extraction_start
        
        if not audio_video_pairs:
            print("❌ No audio files extracted")
            return
        
        # Phase 2: Ultra GPU transcription
        print(f"\\n" + "="*50)
        print("PHASE 2: ULTRA GPU TRANSCRIPTION")
        print("="*50)
        
        transcription_start = time.time()
        results = self.transcribe_ultra_mode(audio_video_pairs)
        transcription_time = time.time() - transcription_start
        total_time = time.time() - overall_start
        
        # Results
        self.show_ultra_results(results, total_time, extraction_time, transcription_time, len(video_files))
    
    def show_ultra_results(self, results, total_time, extraction_time, transcription_time, total_videos):
        """Show ultra results"""
        print("\\n" + "="*55)
        print("🚀 ULTRA TRANSCRIPTION COMPLETE!")
        print("="*55)
        
        successful = [r for r in results if r.get('success', False)]
        failed = [r for r in results if not r.get('success', False)]
        
        print(f"🚀 ULTRA SUMMARY:")
        print(f"   📹 Videos: {len(successful)}/{total_videos}")
        print(f"   ⚡ Total: {total_time:.1f}s ({total_time/60:.1f} min)")
        print(f"   🎵 Audio: {extraction_time:.1f}s")
        print(f"   🚀 GPU: {transcription_time:.1f}s")
        
        if successful:
            avg_time = sum(r['duration'] for r in successful) / len(successful)
            sequential_time = avg_time * len(successful) + extraction_time
            speedup = sequential_time / total_time if total_time > 0 else 1
            
            print(f"\\n🚀 ULTRA SPEED METRICS:")
            print(f"   📈 Avg per video: {avg_time:.1f}s")
            print(f"   🚀 Speedup: {speedup:.1f}x faster")
            print(f"   💰 Time saved: {(sequential_time - total_time)/60:.1f} min")
            
            if torch.cuda.is_available():
                max_memory = torch.cuda.max_memory_allocated() / (1024**3)
                print(f"   🎮 Peak GPU memory: {max_memory:.1f} GB")
            
            # Speed achievements
            if total_time < 120:  # Under 2 minutes
                print(f"\\n🏆 ULTRA TARGET ACHIEVED!")
                print(f"⚡ Completed in under 2 minutes!")
                print(f"🔥 BLAZING ULTRA PERFORMANCE! 🔥")
            elif total_time < 180:  # Under 3 minutes
                print(f"\\n🥇 OUTSTANDING PERFORMANCE!")
                print(f"⚡ Completed in under 3 minutes!")
            
            print(f"\\n✅ COMPLETED VIDEOS:")
            for result in successful:
                speed_icon = "🚀" if result['duration'] < 45 else "⚡"
                print(f"   {speed_icon} {result['video_name']} ({result['duration']:.1f}s)")
            
            print(f"\\n📁 Files saved to: {self.output_path}")
        
        if failed:
            print(f"\\n❌ FAILED: {len(failed)} videos")
        
        # Performance rating
        if total_time < 120:
            print(f"\\n🔥 ULTRA MODE SUCCESS! RTX 3060 BLAZING! 🔥")
        elif total_time < 180:
            print(f"\\n⚡ INCREDIBLE SPEED! RTX 3060 ROCKS! ⚡")
        else:
            print(f"\\n🚀 EXCELLENT! RTX 3060 OPTIMIZED! 🚀")
        print("="*55)


def main():
    # Ultra configuration
    VIDEO_PATH = Path("G:/Projects/POCS/Wisper/Videos")
    OUTPUT_PATH = Path("G:/Projects/POCS/Wisper/transcriptions")
    MODELS_PATH = Path("G:/Projects/POCS/Wisper/GPU_Transcribe/Model")
    MODEL_SIZE = "tiny"
    
    print("🚀 ULTRA-FAST OPTIMIZED VIDEO TRANSCRIPTION")
    print("=" * 55)
    print(f"📹 Videos: {VIDEO_PATH}")
    print(f"📁 Output: {OUTPUT_PATH}")
    print(f"🤖 Models: {MODELS_PATH}")
    print(f"⚡ Model: {MODEL_SIZE}")
    print("=" * 55)
    
    if not VIDEO_PATH.exists():
        print(f"❌ Videos directory not found: {VIDEO_PATH}")
        return
    
    # Create ultra transcriber
    transcriber = UltraFastTranscriber(
        video_path=VIDEO_PATH,
        output_path=OUTPUT_PATH,
        model_size=MODEL_SIZE,
        models_dir=MODELS_PATH
    )
    
    # Run ultra transcription
    transcriber.run_ultra_transcription()


if __name__ == "__main__":
    main()
