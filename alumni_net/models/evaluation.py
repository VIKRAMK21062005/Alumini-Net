# models/evaluation.py
"""
Evaluation and visualization module for Alumni Network recommendation system
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

class RecommendationEvaluator:
    """Evaluate and visualize recommendation system performance"""
    
    def __init__(self, recommendation_engine, alumni_df, student_df):
        """
        Initialize evaluator
        
        Args:
            recommendation_engine: RecommendationEngine instance
            alumni_df: Alumni DataFrame
            student_df: Student DataFrame
        """
        self.engine = recommendation_engine
        self.alumni_df = alumni_df
        self.student_df = student_df
        self.results = {}
        
    def generate_all_recommendations(self):
        """Generate recommendations for all students"""
        all_recommendations = []
        
        for idx, student in self.student_df.iterrows():
            student_id = student['id']
            recommendations = self.engine.get_recommendations(
                student_id, 
                top_n=len(self.alumni_df)  # Get all alumni ranked
            )
            
            for rank, rec in enumerate(recommendations, 1):
                all_recommendations.append({
                    'student_id': student_id,
                    'student_name': student['name'],
                    'alumni_id': rec['alumni']['id'],
                    'alumni_name': rec['alumni']['name'],
                    'rank': rank,
                    'match_score': rec['match_score'],
                    'semantic_similarity': rec['score_breakdown']['semantic_similarity'],
                    'skill_match': rec['score_breakdown']['skill_match'],
                    'industry_interest': rec['score_breakdown']['industry_interest'],
                    'education_match': rec['score_breakdown']['education_match']
                })
        
        self.results['all_recommendations'] = pd.DataFrame(all_recommendations)
        return self.results['all_recommendations']
    
    def plot_score_distribution(self, save_path='score_distribution.png'):
        """
        Plot 1: Distribution of match scores
        """
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Overall score distribution
        axes[0].hist(df['match_score'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        axes[0].axvline(df['match_score'].mean(), color='red', linestyle='--', 
                       label=f'Mean: {df["match_score"].mean():.3f}')
        axes[0].axvline(df['match_score'].median(), color='green', linestyle='--', 
                       label=f'Median: {df["match_score"].median():.3f}')
        axes[0].set_xlabel('Match Score')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Distribution of Match Scores')
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # Top-N recommendations score distribution
        top_n_df = df[df['rank'] <= 3]
        axes[1].hist(top_n_df['match_score'], bins=20, color='lightcoral', 
                    edgecolor='black', alpha=0.7)
        axes[1].axvline(top_n_df['match_score'].mean(), color='red', linestyle='--', 
                       label=f'Mean: {top_n_df["match_score"].mean():.3f}')
        axes[1].set_xlabel('Match Score')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Distribution of Top-3 Recommendation Scores')
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_score_components(self, save_path='score_components.png'):
        """
        Plot 2: Breakdown of score components
        """
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        
        # Get top recommendations for each student
        top_recs = df[df['rank'] <= 3].copy()
        
        # Calculate average contribution of each component
        components = {
            'Semantic\nSimilarity\n(40%)': top_recs['semantic_similarity'].mean(),
            'Skill\nMatch\n(30%)': top_recs['skill_match'].mean(),
            'Industry/\nInterest\n(20%)': top_recs['industry_interest'].mean(),
            'Education\nMatch\n(10%)': top_recs['education_match'].mean()
        }
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Stacked bar chart
        students = top_recs.groupby('student_name').agg({
            'semantic_similarity': 'mean',
            'skill_match': 'mean',
            'industry_interest': 'mean',
            'education_match': 'mean'
        })
        
        students.plot(kind='bar', stacked=True, ax=axes[0], 
                     color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'])
        axes[0].set_xlabel('Students')
        axes[0].set_ylabel('Score Contribution')
        axes[0].set_title('Score Component Breakdown by Student (Top-3 Avg)')
        axes[0].legend(title='Components', bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(axis='y', alpha=0.3)
        
        # Average component contribution
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
        axes[1].bar(components.keys(), components.values(), color=colors, edgecolor='black', alpha=0.8)
        axes[1].set_ylabel('Average Score Contribution')
        axes[1].set_title('Average Score Component Contribution')
        axes[1].tick_params(axis='x', rotation=0)
        axes[1].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for i, (k, v) in enumerate(components.items()):
            axes[1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_correlation_heatmap(self, save_path='correlation_heatmap.png'):
        """
        Plot 3: Correlation heatmap of score components
        """
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        
        # Select score columns
        score_cols = ['match_score', 'semantic_similarity', 'skill_match', 
                     'industry_interest', 'education_match']
        correlation_matrix = df[score_cols].corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, fmt='.3f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Correlation Between Score Components', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_alumni_recommendation_frequency(self, save_path='alumni_frequency.png'):
        """
        Plot 4: How often each alumni appears in top-N recommendations
        """
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Top-3 frequency
        top_3 = df[df['rank'] <= 3]
        alumni_freq = top_3['alumni_name'].value_counts()
        
        axes[0].barh(alumni_freq.index, alumni_freq.values, color='steelblue', edgecolor='black')
        axes[0].set_xlabel('Number of Times in Top-3')
        axes[0].set_ylabel('Alumni')
        axes[0].set_title('Alumni Recommendation Frequency (Top-3)')
        axes[0].grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(alumni_freq.values):
            axes[0].text(v + 0.05, i, str(v), va='center', fontweight='bold')
        
        # Average rank for each alumni
        avg_rank = df.groupby('alumni_name')['rank'].mean().sort_values()
        
        axes[1].barh(avg_rank.index, avg_rank.values, color='coral', edgecolor='black')
        axes[1].set_xlabel('Average Rank')
        axes[1].set_ylabel('Alumni')
        axes[1].set_title('Average Recommendation Rank by Alumni')
        axes[1].grid(axis='x', alpha=0.3)
        axes[1].invert_xaxis()  # Lower rank is better
        
        # Add value labels
        for i, v in enumerate(avg_rank.values):
            axes[1].text(v - 0.2, i, f'{v:.1f}', va='center', ha='right', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_skill_match_analysis(self, save_path='skill_match_analysis.png'):
        """
        Plot 5: Skill match vs final score analysis
        """
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Scatter plot: Skill match vs Total score
        top_recs = df[df['rank'] <= 5]
        axes[0].scatter(top_recs['skill_match'], top_recs['match_score'], 
                       alpha=0.6, s=100, c=top_recs['rank'], cmap='viridis', edgecolors='black')
        axes[0].set_xlabel('Skill Match Score')
        axes[0].set_ylabel('Total Match Score')
        axes[0].set_title('Skill Match vs Total Match Score (Top-5)')
        axes[0].grid(True, alpha=0.3)
        
        # Add correlation line
        z = np.polyfit(top_recs['skill_match'], top_recs['match_score'], 1)
        p = np.poly1d(z)
        axes[0].plot(top_recs['skill_match'].sort_values(), 
                    p(top_recs['skill_match'].sort_values()), 
                    "r--", alpha=0.8, linewidth=2, label=f'Trend line')
        axes[0].legend()
        
        cbar = plt.colorbar(axes[0].collections[0], ax=axes[0])
        cbar.set_label('Rank', rotation=270, labelpad=15)
        
        # Box plot: Score distribution by rank
        rank_data = [df[df['rank'] == i]['match_score'].values for i in range(1, 6)]
        bp = axes[1].boxplot(rank_data, labels=[f'Rank {i}' for i in range(1, 6)],
                            patch_artist=True, notch=True)
        
        # Color the boxes
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#95E1D3']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        axes[1].set_xlabel('Recommendation Rank')
        axes[1].set_ylabel('Match Score')
        axes[1].set_title('Match Score Distribution by Rank')
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_coverage_analysis(self, save_path='coverage_analysis.png'):
        """
        Plot 6: Coverage analysis - quality of recommendations
        """
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Score threshold coverage
        thresholds = np.arange(0.3, 0.8, 0.05)
        coverage = []
        
        for threshold in thresholds:
            students_with_match = df[df['match_score'] >= threshold]['student_id'].nunique()
            coverage.append(students_with_match / len(self.student_df) * 100)
        
        axes[0, 0].plot(thresholds, coverage, marker='o', linewidth=2, markersize=8, color='teal')
        axes[0, 0].fill_between(thresholds, coverage, alpha=0.3, color='teal')
        axes[0, 0].set_xlabel('Score Threshold')
        axes[0, 0].set_ylabel('Coverage (%)')
        axes[0, 0].set_title('Student Coverage at Different Score Thresholds')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=100, color='red', linestyle='--', alpha=0.5, label='100% Coverage')
        axes[0, 0].legend()
        
        # 2. Top-N recommendation quality
        top_ns = [1, 2, 3, 5, 10]
        avg_scores = []
        
        for n in top_ns:
            avg_score = df[df['rank'] <= n]['match_score'].mean()
            avg_scores.append(avg_score)
        
        axes[0, 1].bar(range(len(top_ns)), avg_scores, color='coral', 
                      edgecolor='black', alpha=0.7)
        axes[0, 1].set_xticks(range(len(top_ns)))
        axes[0, 1].set_xticklabels([f'Top-{n}' for n in top_ns])
        axes[0, 1].set_ylabel('Average Match Score')
        axes[0, 1].set_title('Average Match Score by Top-N')
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(avg_scores):
            axes[0, 1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Student-wise best match scores
        best_matches = df.groupby('student_name')['match_score'].max().sort_values(ascending=False)
        
        axes[1, 0].barh(range(len(best_matches)), best_matches.values, color='steelblue', 
                       edgecolor='black', alpha=0.7)
        axes[1, 0].set_yticks(range(len(best_matches)))
        axes[1, 0].set_yticklabels(best_matches.index)
        axes[1, 0].set_xlabel('Best Match Score')
        axes[1, 0].set_title('Best Match Score per Student')
        axes[1, 0].grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(best_matches.values):
            axes[1, 0].text(v + 0.01, i, f'{v:.3f}', va='center', fontweight='bold')
        
        # 4. Cumulative distribution
        sorted_scores = np.sort(df[df['rank'] <= 3]['match_score'].values)
        cumulative = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores) * 100
        
        axes[1, 1].plot(sorted_scores, cumulative, linewidth=2, color='purple')
        axes[1, 1].fill_between(sorted_scores, cumulative, alpha=0.3, color='purple')
        axes[1, 1].set_xlabel('Match Score')
        axes[1, 1].set_ylabel('Cumulative Percentage')
        axes[1, 1].set_title('Cumulative Distribution of Top-3 Match Scores')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Score = 0.5')
        axes[1, 1].axhline(y=50, color='green', linestyle='--', alpha=0.5, label='50th Percentile')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def generate_summary_report(self, save_path='summary_report.txt'):
        """
        Generate a text summary report of the evaluation
        """
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        top_3 = df[df['rank'] <= 3]
        
        report = []
        report.append("="*80)
        report.append("ALUMNI NETWORK RECOMMENDATION SYSTEM - EVALUATION REPORT")
        report.append("="*80)
        report.append("")
        
        # Overall statistics
        report.append("OVERALL STATISTICS")
        report.append("-"*80)
        report.append(f"Total Students: {len(self.student_df)}")
        report.append(f"Total Alumni: {len(self.alumni_df)}")
        report.append(f"Total Recommendations Generated: {len(df)}")
        report.append("")
        
        # Score statistics
        report.append("MATCH SCORE STATISTICS")
        report.append("-"*80)
        report.append(f"Overall Mean Score: {df['match_score'].mean():.4f}")
        report.append(f"Overall Median Score: {df['match_score'].median():.4f}")
        report.append(f"Overall Std Dev: {df['match_score'].std():.4f}")
        report.append(f"Min Score: {df['match_score'].min():.4f}")
        report.append(f"Max Score: {df['match_score'].max():.4f}")
        report.append("")
        report.append(f"Top-3 Mean Score: {top_3['match_score'].mean():.4f}")
        report.append(f"Top-3 Median Score: {top_3['match_score'].median():.4f}")
        report.append(f"Top-3 Std Dev: {top_3['match_score'].std():.4f}")
        report.append("")
        
        # Component contributions
        report.append("AVERAGE COMPONENT CONTRIBUTIONS (Top-3)")
        report.append("-"*80)
        report.append(f"Semantic Similarity: {top_3['semantic_similarity'].mean():.4f}")
        report.append(f"Skill Match: {top_3['skill_match'].mean():.4f}")
        report.append(f"Industry/Interest: {top_3['industry_interest'].mean():.4f}")
        report.append(f"Education Match: {top_3['education_match'].mean():.4f}")
        report.append("")
        
        # Coverage analysis
        report.append("COVERAGE ANALYSIS")
        report.append("-"*80)
        for threshold in [0.4, 0.5, 0.6, 0.7]:
            count = df[df['match_score'] >= threshold]['student_id'].nunique()
            percentage = count / len(self.student_df) * 100
            report.append(f"Students with score >= {threshold}: {count}/{len(self.student_df)} ({percentage:.1f}%)")
        report.append("")
        
        # Alumni distribution
        report.append("ALUMNI RECOMMENDATION FREQUENCY (Top-3)")
        report.append("-"*80)
        alumni_freq = top_3['alumni_name'].value_counts()
        for alumni, count in alumni_freq.items():
            report.append(f"{alumni}: {count} times")
        report.append("")
        
        report.append("="*80)
        report.append("END OF REPORT")
        report.append("="*80)
        
        # Save report
        report_text = "\n".join(report)
        with open(save_path, 'w') as f:
            f.write(report_text)
        
        print(f"✓ Saved: {save_path}")
        print("\n" + report_text)
        
        return report_text
    
    def generate_all_visualizations(self, output_dir='evaluation_results'):
        """
        Generate all evaluation visualizations at once
        
        Args:
            output_dir: Directory to save all visualizations
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*80)
        print("GENERATING EVALUATION VISUALIZATIONS")
        print("="*80 + "\n")
        
        print("Generating all recommendations...")
        self.generate_all_recommendations()
        print(f"✓ Generated {len(self.results['all_recommendations'])} recommendation records\n")
        
        print("Creating visualizations...")
        print("-"*80)
        
        self.plot_score_distribution(f'{output_dir}/1_score_distribution.png')
        self.plot_score_components(f'{output_dir}/2_score_components.png')
        self.plot_correlation_heatmap(f'{output_dir}/3_correlation_heatmap.png')
        self.plot_alumni_recommendation_frequency(f'{output_dir}/4_alumni_frequency.png')
        self.plot_skill_match_analysis(f'{output_dir}/5_skill_match_analysis.png')
        self.plot_coverage_analysis(f'{output_dir}/6_coverage_analysis.png')
        self.generate_summary_report(f'{output_dir}/summary_report.txt')
        
        print("-"*80)
        print(f"\n✅ All visualizations saved to '{output_dir}/' directory")
        print("\nGenerated files:")
        print("  1. 1_score_distribution.png")
        print("  2. 2_score_components.png")
        print("  3. 3_correlation_heatmap.png")
        print("  4. 4_alumni_frequency.png")
        print("  5. 5_skill_match_analysis.png")
        print("  6. 6_coverage_analysis.png")
        print("  7. summary_report.txt")
        print("\n" + "="*80)