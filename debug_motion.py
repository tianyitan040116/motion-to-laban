import numpy as np
from m2l import LaMoGenFullExtractor # Ensure you save the previous long code as m2l.py

def debug_real_motion(npy_path):
    print(f"🚀 Starting to load real motion file: {npy_path}")
    
    try:
        # 1. Load data
        poses = np.load(npy_path)
        print(f"📊 Original data shape: {poses.shape}")
        
        # 2. Shape safety check: if 4D (Batch, T, J, 3), take the first Batch
        if len(poses.shape) == 4:
            poses = poses[0]
            print(f"   -> After reducing dimensions, current data shape: {poses.shape}")

        # 3. Run full Laban extractor
        extractor = LaMoGenFullExtractor(fps=20) 
        intervals = extractor.process(poses)
        
        # 4. Print clear structured parsing results
        print("\n=== 🎯 Full Laban Motion Segmentation Results ===")
        print(extractor.format_for_llm(intervals))
        print("=====================================\n")

    except FileNotFoundError:
        print(f"❌ File not found: {npy_path}, please check if the path is correct!")
    except Exception as e:
        print(f"❌ Error occurred: {e}")

if __name__ == "__main__":
    # You can switch to 000000.npy or 000001.npy at any time to test different motions
    debug_real_motion("m2l/000000.npy")