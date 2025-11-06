#!/usr/bin/env python3
"""
Streamlit Image Enhancement UI Launcher
"""

import subprocess
import sys

def main():
    print("🎨 Starting Streamlit Image Enhancement UI...")
    print("=" * 60)
    print("🌐 Web interface will be available at:")
    print("   Local: http://localhost:8501")
    print("=" * 60)
    print("🎯 Two Processing Modes:")
    print("   🚀 Complete Pipeline: One-click full processing")
    print("   🔧 Step-by-Step: Interactive control over each stage")
    print("=" * 60)
    print()
    
    try:
        # Run streamlit app
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port=8501",
            "--server.address=localhost",
            "--theme.base=dark"
        ])
        
    except KeyboardInterrupt:
        print("\n👋 Shutting down Streamlit UI...")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Please install required packages:")
        print("pip install streamlit opencv-python matplotlib pillow numpy scipy")
        sys.exit(1)

if __name__ == "__main__":
    main()

