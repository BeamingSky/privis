# main.py
"""
Privacy Guard – Entry Point
Starts the webcam-based screen privacy detection system.
"""

import sys

def main():
    try:
        import screen  # starts the webcam loop
    except KeyboardInterrupt:
        print("\n[INFO] Privacy Guard stopped by user.")
    except Exception as e:
        print(f"[ERROR] Application failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
