# setup.py
import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    requirements = [
        'flask',
        'flask-cors', 
        'scikit-learn',
        'pandas',
        'numpy',
        'matplotlib',
        'seaborn',
        'plotly',
        'wordcloud',
        'jupyter',
        'ipywidgets',
        'joblib'
    ]
    
    print("📦 Installing required packages...")
    for package in requirements:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ {package} installed successfully")
        except subprocess.CalledProcessError:
            print(f"❌ Failed to install {package}")
    
    print("\n🎉 All packages installed successfully!")

def create_directories():
    """Create necessary directories"""
    directories = ['artifacts', 'static', 'templates']
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✅ Created directory: {directory}")
        else:
            print(f"📁 Directory already exists: {directory}")

def verify_setup():
    """Verify that setup completed successfully"""
    print("\n🔍 Verifying setup...")
    
    # Check if main files exist
    main_files = ['enhanced_app.py', 'templates/index.html']
    all_exist = True
    
    for file in main_files:
        if os.path.exists(file):
            print(f"✅ {file} - Found")
        else:
            print(f"❌ {file} - Missing")
            all_exist = False
    
    if all_exist:
        print("\n🎉 Setup completed successfully!")
        print("\n🚀 To run the application:")
        print("   python enhanced_app.py")
        print("\n🌐 Then open: http://localhost:5000")
    else:
        print("\n❌ Setup incomplete. Please check the missing files.")

if __name__ == "__main__":
    print("🚀 Enhanced Recommender System Setup")
    print("=" * 50)
    
    create_directories()
    install_requirements()
    verify_setup()