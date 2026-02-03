# minimal_evaluation_test.py
"""
Minimal test to generate just one graph
This helps identify where the issue is
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

print("\n" + "="*80)
print("MINIMAL EVALUATION TEST")
print("="*80 + "\n")

# Set matplotlib backend before importing pyplot
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
print(f"✓ Using matplotlib backend: {matplotlib.get_backend()}\n")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Step 1: Load your data
print("Step 1: Loading data...")
try:
    from alumni_net.data.data_loader import DataLoader
    data_loader = DataLoader()
    alumni_df, student_df = data_loader.load_data()
    print(f"✓ Loaded {len(alumni_df)} alumni and {len(student_df)} students\n")
except Exception as e:
    print(f"✗ Error loading data: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 2: Process profiles
print("Step 2: Processing profiles...")
try:
    from alumni_net.models.profile_processor import ProfileProcessor
    profile_processor = ProfileProcessor()
    profile_processor.process_profiles(alumni_df, student_df)
    print("✓ Profiles processed\n")
except Exception as e:
    print(f"✗ Error processing profiles: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 3: Initialize recommendation engine
print("Step 3: Initializing recommendation engine...")
try:
    from alumni_net.models.recommendation_engine import RecommendationEngine
    recommendation_engine = RecommendationEngine(profile_processor)
    recommendation_engine.fit(alumni_df, student_df)
    print("✓ Engine initialized\n")
except Exception as e:
    print(f"✗ Error initializing engine: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 4: Generate recommendations for all students
print("Step 4: Generating recommendations...")
try:
    all_recommendations = []
    
    for idx, student in student_df.iterrows():
        student_id = student['id']
        print(f"  Processing student: {student['name']}...", end='')
        
        recommendations = recommendation_engine.get_recommendations(student_id, top_n=len(alumni_df))
        
        for rank, rec in enumerate(recommendations, 1):
            all_recommendations.append({
                'student_id': student_id,
                'student_name': student['name'],
                'alumni_name': rec['alumni']['name'],
                'rank': rank,
                'match_score': rec['match_score']
            })
        print(" Done")
    
    results_df = pd.DataFrame(all_recommendations)
    print(f"\n✓ Generated {len(results_df)} recommendation records\n")
except Exception as e:
    print(f"\n✗ Error generating recommendations: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 5: Create output directory
print("Step 5: Creating output directory...")
try:
    output_dir = 'evaluation_results'
    os.makedirs(output_dir, exist_ok=True)
    print(f"✓ Directory '{output_dir}' ready\n")
except Exception as e:
    print(f"✗ Error creating directory: {e}\n")
    sys.exit(1)

# Step 6: Generate ONE simple graph
print("Step 6: Generating test graph...")
try:
    # Simple histogram
    plt.figure(figsize=(12, 6))
    plt.hist(results_df['match_score'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(results_df['match_score'].mean(), color='red', linestyle='--', linewidth=2,
                label=f'Mean: {results_df["match_score"].mean():.3f}')
    plt.xlabel('Match Score', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Match Scores', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(axis='y', alpha=0.3)
    
    # Save the plot
    output_path = os.path.join(output_dir, 'test_score_distribution.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Check if file was created
    if os.path.exists(output_path):
        file_size = os.path.getsize(output_path)
        print(f"✓ Graph saved successfully!")
        print(f"  Location: {output_path}")
        print(f"  File size: {file_size:,} bytes")
        print(f"  Absolute path: {os.path.abspath(output_path)}")
    else:
        print(f"✗ File was not created at: {output_path}")
        
except Exception as e:
    print(f"✗ Error creating graph: {e}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*80)
print("TEST COMPLETE!")
print("="*80)
print(f"\nCheck the '{output_dir}' folder for your graph.\n")

# Print summary statistics
print("Summary Statistics:")
print(f"  - Total recommendations: {len(results_df)}")
print(f"  - Mean score: {results_df['match_score'].mean():.4f}")
print(f"  - Median score: {results_df['match_score'].median():.4f}")
print(f"  - Min score: {results_df['match_score'].min():.4f}")
print(f"  - Max score: {results_df['match_score'].max():.4f}")
print()