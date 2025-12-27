"""
Automatic VOC 2007 Dataset Downloader
Downloads and extracts Pascal VOC 2007 dataset automatically
"""

import os
import urllib.request
import tarfile
import sys
from pathlib import Path

def download_with_progress(url, output_path):
    """Download file with progress bar"""
    def reporthook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        sys.stdout.write(f"\rDownloading... {percent}% [{count * block_size / 1024 / 1024:.1f}MB / {total_size / 1024 / 1024:.1f}MB]")
        sys.stdout.flush()
    
    urllib.request.urlretrieve(url, output_path, reporthook)
    print("\n✓ Download complete!")

def main():
    # Paths
    script_dir = Path(__file__).parent
    data_dir = script_dir / 'data'
    tar_file = data_dir / 'VOCtrainval_07-Jun-2007.tar'
    
    # Create data directory
    data_dir.mkdir(exist_ok=True)
    
    print("="*70)
    print("  VOC 2007 Dataset Automatic Downloader")
    print("="*70)
    print()
    
    # Check if already downloaded
    voc_dir = data_dir / 'VOCdevkit' / 'VOC2007'
    if voc_dir.exists() and (voc_dir / 'JPEGImages').exists():
        print("✓ VOC 2007 dataset already exists!")
        print(f"  Location: {voc_dir}")
        
        # Count images
        num_images = len(list((voc_dir / 'JPEGImages').glob('*.jpg')))
        print(f"  Found {num_images} images")
        
        response = input("\nDataset exists. Re-download? (y/N): ")
        if response.lower() != 'y':
            print("\nSkipping download. You can now run train.py")
            return
        
        # Clean up old data
        import shutil
        print("\nRemoving old dataset...")
        shutil.rmtree(data_dir / 'VOCdevkit', ignore_errors=True)
    
    # Download dataset
    print("\n[Step 1/2] Downloading VOC 2007 dataset...")
    print("  Size: ~450MB")
    print("  This may take several minutes...")
    print()
    
    # Try multiple mirrors
    mirrors = [
        "https://pjreddie.com/media/files/VOCtrainval_07-Jun-2007.tar",
        "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_07-Jun-2007.tar",
    ]
    
    download_success = False
    for i, url in enumerate(mirrors, 1):
        try:
            print(f"Trying mirror {i}/{len(mirrors)}: {url}")
            download_with_progress(url, tar_file)
            download_success = True
            break
        except Exception as e:
            print(f"\n✗ Mirror {i} failed: {e}")
            if i < len(mirrors):
                print("  Trying next mirror...\n")
    
    if not download_success:
        print("\n✗ All mirrors failed!")
        print("\nPlease manually download from:")
        print("  https://pjreddie.com/media/files/VOCtrainval_07-Jun-2007.tar")
        print(f"\nSave to: {tar_file}")
        print("Then re-run this script to extract.")
        return
    
    # Extract dataset
    print("\n[Step 2/2] Extracting dataset...")
    print("  This may take a few minutes...")
    
    try:
        with tarfile.open(tar_file, 'r') as tar:
            # Get total members for progress
            members = tar.getmembers()
            total = len(members)
            
            for i, member in enumerate(members, 1):
                tar.extract(member, data_dir)
                if i % 100 == 0 or i == total:
                    percent = int(i * 100 / total)
                    sys.stdout.write(f"\rExtracting... {percent}% [{i}/{total} files]")
                    sys.stdout.flush()
        
        print("\n✓ Extraction complete!")
        
    except Exception as e:
        print(f"\n✗ Extraction failed: {e}")
        print("\nPlease manually extract the tar file:")
        print(f"  File: {tar_file}")
        print(f"  Extract to: {data_dir}")
        return
    
    # Verify dataset
    print("\n[Verification]")
    voc_dir = data_dir / 'VOCdevkit' / 'VOC2007'
    
    if not voc_dir.exists():
        print("✗ VOC directory not found after extraction!")
        return
    
    # Check required directories
    required_dirs = ['Annotations', 'ImageSets', 'JPEGImages']
    for dir_name in required_dirs:
        dir_path = voc_dir / dir_name
        if dir_path.exists():
            num_files = len(list(dir_path.glob('*')))
            print(f"  ✓ {dir_name}: {num_files} files")
        else:
            print(f"  ✗ {dir_name}: NOT FOUND")
    
    # Count train/val images
    imagesets_dir = voc_dir / 'ImageSets' / 'Main'
    if imagesets_dir.exists():
        train_file = imagesets_dir / 'train.txt'
        val_file = imagesets_dir / 'val.txt'
        
        if train_file.exists():
            train_count = len(train_file.read_text().strip().split('\n'))
            print(f"  ✓ Training images: {train_count}")
        
        if val_file.exists():
            val_count = len(val_file.read_text().strip().split('\n'))
            print(f"  ✓ Validation images: {val_count}")
    
    # Clean up tar file
    print("\n[Cleanup]")
    if tar_file.exists():
        tar_size = tar_file.stat().st_size / 1024 / 1024
        response = input(f"\nDelete downloaded tar file ({tar_size:.1f}MB)? (Y/n): ")
        if response.lower() != 'n':
            tar_file.unlink()
            print("✓ Tar file deleted")
    
    print("\n" + "="*70)
    print("  VOC 2007 Dataset Setup Complete!")
    print("="*70)
    print(f"\n  Dataset location: {voc_dir}")
    print("\n  You can now run: python train.py")
    print("="*70)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nDownload cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
