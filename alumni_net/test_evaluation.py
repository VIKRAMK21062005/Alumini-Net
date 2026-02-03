# test_evaluation.py
"""
Test script to run evaluation and generate all visualizations
"""

import sys
import os

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from alumni_net.data.data_loader import DataLoader
from alumni_net.models.profile_processor import ProfileProcessor
from alumni_net.models.recommendation_engine import RecommendationEngine
from alumni_net.models.evaluation import RecommendationEvaluator

def main():
    """Main function to run evaluation"""
    
    print("\n" + "="*80)
    print("🎓 ALUMNI NETWORK - RECOMMENDATION SYSTEM EVALUATION")
    print("="*80 + "\n")
    
    # Step 1: Load data
    print("📊 Step 1: Loading data...")
    data_loader = DataLoader()
    alumni_df, student_df = data_loader.load_data()
    print(f"   ✓ Loaded {len(alumni_df)} alumni and {len(student_df)} students\n")
    
    # Step 2: Process profiles
    print("🔄 Step 2: Processing profiles with NLP...")
    profile_processor = ProfileProcessor()
    profile_processor.process_profiles(alumni_df, student_df)
    print("   ✓ Profile processing complete\n")
    
    # Step 3: Initialize recommendation engine
    print("🤖 Step 3: Initializing recommendation engine...")
    recommendation_engine = RecommendationEngine(profile_processor)
    recommendation_engine.fit(alumni_df, student_df)
    print("   ✓ Recommendation engine ready\n")
    
    # Step 4: Run evaluation
    print("📈 Step 4: Running evaluation and generating visualizations...")
    print("-"*80)
    
    evaluator = RecommendationEvaluator(
        recommendation_engine=recommendation_engine,
        alumni_df=alumni_df,
        student_df=student_df
    )
    
    # Generate all visualizations
    evaluator.generate_all_visualizations(output_dir='evaluation_results')
    
    print("\n" + "="*80)
    print("✅ EVALUATION COMPLETE!")
    print("="*80)
    print("\n📁 Check the 'evaluation_results' folder for all graphs and reports.\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Evaluation interrupted by user.")
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()