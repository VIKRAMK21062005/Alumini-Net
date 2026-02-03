# test_graph_simple.py
"""
Simple test to check if matplotlib is working
Run this first to diagnose the issue
"""

import sys
import os

print("="*80)
print("TESTING GRAPH GENERATION")
print("="*80)

# Test 1: Check imports
print("\n1. Testing imports...")
try:
    import matplotlib
    print(f"   ✓ matplotlib version: {matplotlib.__version__}")
except ImportError as e:
    print(f"   ✗ matplotlib not found: {e}")
    print("   Run: pip install matplotlib")
    sys.exit(1)

try:
    import seaborn
    print(f"   ✓ seaborn version: {seaborn.__version__}")
except ImportError as e:
    print(f"   ✗ seaborn not found: {e}")
    print("   Run: pip install seaborn")
    sys.exit(1)

try:
    import numpy
    print(f"   ✓ numpy version: {numpy.__version__}")
except ImportError as e:
    print(f"   ✗ numpy not found: {e}")
    sys.exit(1)

try:
    import pandas
    print(f"   ✓ pandas version: {pandas.__version__}")
except ImportError as e:
    print(f"   ✗ pandas not found: {e}")
    sys.exit(1)

# Test 2: Check matplotlib backend
print("\n2. Checking matplotlib backend...")
import matplotlib.pyplot as plt
print(f"   Backend: {matplotlib.get_backend()}")

# Set non-interactive backend (important for saving without display)
matplotlib.use('Agg')
print(f"   Set backend to: Agg (for file saving)")

# Test 3: Try creating a simple plot
print("\n3. Testing simple plot creation...")
try:
    plt.figure(figsize=(10, 6))
    plt.plot([1, 2, 3, 4], [1, 4, 2, 3])
    plt.title("Test Plot")
    plt.xlabel("X axis")
    plt.ylabel("Y axis")
    plt.savefig('test_plot.png', dpi=150)
    plt.close()
    
    if os.path.exists('test_plot.png'):
        print("   ✓ Successfully created test_plot.png")
        print(f"   File size: {os.path.getsize('test_plot.png')} bytes")
    else:
        print("   ✗ File not created")
except Exception as e:
    print(f"   ✗ Error creating plot: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Check directory permissions
print("\n4. Checking directory permissions...")
try:
    test_dir = 'evaluation_results'
    os.makedirs(test_dir, exist_ok=True)
    test_file = os.path.join(test_dir, 'test.txt')
    with open(test_file, 'w') as f:
        f.write('test')
    os.remove(test_file)
    print(f"   ✓ Can write to {test_dir}/ directory")
except Exception as e:
    print(f"   ✗ Cannot write to directory: {e}")

# Test 5: Create a test graph with seaborn
print("\n5. Testing seaborn plot...")
try:
    import seaborn as sns
    import numpy as np
    
    data = np.random.randn(100)
    plt.figure(figsize=(10, 6))
    sns.histplot(data, kde=True)
    plt.title("Test Seaborn Plot")
    plt.savefig('test_seaborn.png', dpi=150)
    plt.close()
    
    if os.path.exists('test_seaborn.png'):
        print("   ✓ Successfully created test_seaborn.png")
    else:
        print("   ✗ Seaborn plot not created")
except Exception as e:
    print(f"   ✗ Error creating seaborn plot: {e}")

print("\n" + "="*80)
print("DIAGNOSTIC COMPLETE")
print("="*80)
print("\nIf all tests passed, the issue might be in your evaluation code.")
print("Please run your evaluation script and share any error messages.\n")