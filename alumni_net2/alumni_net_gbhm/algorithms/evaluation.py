# algorithms/evaluation.py
"""
Evaluation and visualization module for GBHM Algorithm
Generates comprehensive graphs and analysis
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict
import os

class GBHMEvaluator:
    """Evaluate and visualize GBHM recommendation system performance"""
    
    def __init__(self, matcher, alumni_df, student_df):
        """
        Initialize evaluator
        
        Args:
            matcher: GBHMMatcher instance
            alumni_df: Alumni DataFrame
            student_df: Student DataFrame
        """
        self.matcher = matcher
        self.alumni_df = alumni_df
        self.student_df = student_df
        self.results = {}
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
    
    def generate_all_recommendations(self):
        """Generate recommendations for all students"""
        all_recommendations = []
        
        for idx, student in self.student_df.iterrows():
            student_id = student['id']
            recommendations = self.matcher.get_recommendations(student_id, top_n=len(self.alumni_df))
            
            for rank, rec in enumerate(recommendations, 1):
                breakdown = rec['score_breakdown']
                all_recommendations.append({
                    'student_id': student_id,
                    'student_name': student['name'],
                    'alumni_id': rec['alumni_id'],
                    'alumni_name': rec['alumni_name'],
                    'rank': rank,
                    'total_score': rec['total_score'],
                    'university_score': breakdown.get('university', 0),
                    'industry_score': breakdown.get('industry', 0),
                    'degree_score': breakdown.get('degree', 0),
                    'skills_score': breakdown.get('skills', 0),
                    'interests_score': breakdown.get('interests', 0),
                    'mentoring_score': breakdown.get('mentoring', 0),
                    'company_score': breakdown.get('company', 0),
                    'availability_score': breakdown.get('availability', 0)
                })
        
        self.results['all_recommendations'] = pd.DataFrame(all_recommendations)
        return self.results['all_recommendations']
    
    def plot_score_distribution(self, save_path='score_distribution.png'):
        """Plot 1: Distribution of match scores"""
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Overall score distribution
        axes[0].hist(df['total_score'], bins=25, color='skyblue', edgecolor='black', alpha=0.7)
        axes[0].axvline(df['total_score'].mean(), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {df["total_score"].mean():.1f}')
        axes[0].axvline(df['total_score'].median(), color='green', linestyle='--', linewidth=2,
                       label=f'Median: {df["total_score"].median():.1f}')
        axes[0].set_xlabel('Match Score (Points)', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
        axes[0].set_title('Distribution of All Match Scores', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(axis='y', alpha=0.3)
        
        # Top-3 recommendations score distribution
        top_3_df = df[df['rank'] <= 3]
        axes[1].hist(top_3_df['total_score'], bins=15, color='coral', edgecolor='black', alpha=0.7)
        axes[1].axvline(top_3_df['total_score'].mean(), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {top_3_df["total_score"].mean():.1f}')
        axes[1].set_xlabel('Match Score (Points)', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
        axes[1].set_title('Distribution of Top-3 Recommendation Scores', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_hierarchical_components(self, save_path='hierarchical_components.png'):
        """Plot 2: GBHM Hierarchical Component Breakdown"""
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        top_recs = df[df['rank'] <= 3]
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Component contributions by student
        component_cols = ['university_score', 'industry_score', 'degree_score', 
                         'skills_score', 'interests_score', 'mentoring_score',
                         'company_score', 'availability_score']
        
        students = top_recs.groupby('student_name')[component_cols].mean()
        
        # Rename columns for better display
        students.columns = ['University', 'Industry', 'Degree', 'Skills', 
                           'Interests', 'Mentoring', 'Company', 'Availability']
        
        students.plot(kind='bar', stacked=True, ax=axes[0], 
                     colormap='tab10', width=0.7)
        axes[0].set_xlabel('Students', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Score Contribution (Points)', fontsize=12, fontweight='bold')
        axes[0].set_title('GBHM Score Breakdown by Student (Top-3 Avg)', 
                         fontsize=14, fontweight='bold')
        axes[0].legend(title='Components', bbox_to_anchor=(1.05, 1), 
                      loc='upper left', fontsize=9)
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(axis='y', alpha=0.3)
        
        # Average component weights
        avg_components = top_recs[component_cols].mean()
        avg_components.index = ['University\n(200pts)', 'Industry\n(160pts)', 
                               'Degree\n(100pts)', 'Skills\n(90pts/skill)',
                               'Interests\n(70pts/int)', 'Mentoring\n(50pts/area)',
                               'Company\n(50pts)', 'Availability\n(50pts)']
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(avg_components)))
        bars = axes[1].bar(range(len(avg_components)), avg_components.values, 
                          color=colors, edgecolor='black', alpha=0.8)
        axes[1].set_xticks(range(len(avg_components)))
        axes[1].set_xticklabels(avg_components.index, rotation=45, ha='right', fontsize=9)
        axes[1].set_ylabel('Average Score Contribution', fontsize=12, fontweight='bold')
        axes[1].set_title('Average Component Contribution (Hierarchical Levels)', 
                         fontsize=14, fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_matching_levels_analysis(self, save_path='matching_levels.png'):
        """Plot 3: Analysis by GBHM Hierarchical Levels"""
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        top_recs = df[df['rank'] <= 3]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Level 0: Exact Matches (0 hops)
        level0_cols = ['university_score', 'industry_score', 'degree_score']
        level0_avg = top_recs[level0_cols].mean()
        level0_avg.index = ['University', 'Industry', 'Degree']
        
        axes[0, 0].bar(level0_avg.index, level0_avg.values, 
                      color=['#FF6B6B', '#4ECDC4', '#45B7D1'], 
                      edgecolor='black', alpha=0.8)
        axes[0, 0].set_title('Level 0: Exact Matches (0 hops)', 
                           fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Average Score', fontsize=11)
        axes[0, 0].grid(axis='y', alpha=0.3)
        for i, v in enumerate(level0_avg.values):
            axes[0, 0].text(i, v + 2, f'{v:.1f}', ha='center', 
                          fontweight='bold', fontsize=10)
        
        # Level 1: Skill Bridges (1 hop)
        level1_cols = ['skills_score', 'interests_score']
        level1_avg = top_recs[level1_cols].mean()
        level1_avg.index = ['Skills', 'Interests']
        
        axes[0, 1].bar(level1_avg.index, level1_avg.values,
                      color=['#FFA07A', '#98D8C8'], 
                      edgecolor='black', alpha=0.8)
        axes[0, 1].set_title('Level 1: Skill Bridges (1 hop)', 
                           fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('Average Score', fontsize=11)
        axes[0, 1].grid(axis='y', alpha=0.3)
        for i, v in enumerate(level1_avg.values):
            axes[0, 1].text(i, v + 2, f'{v:.1f}', ha='center', 
                          fontweight='bold', fontsize=10)
        
        # Level 2: Mentoring Match (2 hops)
        mentoring_avg = top_recs['mentoring_score'].mean()
        axes[1, 0].bar(['Mentoring'], [mentoring_avg], 
                      color='#F6D55C', edgecolor='black', alpha=0.8, width=0.5)
        axes[1, 0].set_title('Level 2: Mentoring Match (2 hops)', 
                           fontsize=12, fontweight='bold')
        axes[1, 0].set_ylabel('Average Score', fontsize=11)
        axes[1, 0].grid(axis='y', alpha=0.3)
        axes[1, 0].text(0, mentoring_avg + 2, f'{mentoring_avg:.1f}', 
                       ha='center', fontweight='bold', fontsize=10)
        
        # Additional Factors
        additional_cols = ['company_score', 'availability_score']
        additional_avg = top_recs[additional_cols].mean()
        additional_avg.index = ['Company', 'Availability']
        
        axes[1, 1].bar(additional_avg.index, additional_avg.values,
                      color=['#ED553B', '#20639B'], 
                      edgecolor='black', alpha=0.8)
        axes[1, 1].set_title('Additional Matching Factors', 
                           fontsize=12, fontweight='bold')
        axes[1, 1].set_ylabel('Average Score', fontsize=11)
        axes[1, 1].grid(axis='y', alpha=0.3)
        for i, v in enumerate(additional_avg.values):
            axes[1, 1].text(i, v + 2, f'{v:.1f}', ha='center', 
                          fontweight='bold', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_alumni_frequency(self, save_path='alumni_frequency.png'):
        """Plot 4: Alumni recommendation frequency"""
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Top-3 frequency
        top_3 = df[df['rank'] <= 3]
        alumni_freq = top_3['alumni_name'].value_counts()
        
        axes[0].barh(alumni_freq.index, alumni_freq.values, 
                    color='steelblue', edgecolor='black', alpha=0.8)
        axes[0].set_xlabel('Number of Times in Top-3', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Alumni', fontsize=12, fontweight='bold')
        axes[0].set_title('Alumni Recommendation Frequency (Top-3)', 
                         fontsize=14, fontweight='bold')
        axes[0].grid(axis='x', alpha=0.3)
        
        for i, v in enumerate(alumni_freq.values):
            axes[0].text(v + 0.05, i, str(v), va='center', fontweight='bold')
        
        # Average rank and score
        alumni_stats = df.groupby('alumni_name').agg({
            'rank': 'mean',
            'total_score': 'mean'
        }).sort_values('total_score', ascending=False)
        
        x = np.arange(len(alumni_stats))
        width = 0.35
        
        ax2 = axes[1]
        ax2_twin = ax2.twinx()
        
        bars1 = ax2.bar(x - width/2, alumni_stats['total_score'], width,
                       label='Avg Score', color='coral', edgecolor='black', alpha=0.8)
        bars2 = ax2_twin.bar(x + width/2, alumni_stats['rank'], width,
                            label='Avg Rank', color='lightgreen', edgecolor='black', alpha=0.8)
        
        ax2.set_xlabel('Alumni', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Average Match Score', fontsize=11, fontweight='bold', color='coral')
        ax2_twin.set_ylabel('Average Rank (lower is better)', fontsize=11, 
                           fontweight='bold', color='green')
        ax2.set_title('Alumni Performance Metrics', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(alumni_stats.index, rotation=45, ha='right')
        ax2.tick_params(axis='y', labelcolor='coral')
        ax2_twin.tick_params(axis='y', labelcolor='green')
        ax2_twin.invert_yaxis()  # Lower rank is better
        
        ax2.legend(loc='upper left')
        ax2_twin.legend(loc='upper right')
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_score_analysis(self, save_path='score_analysis.png'):
        """Plot 5: Comprehensive score analysis"""
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Box plot by rank
        rank_data = [df[df['rank'] == i]['total_score'].values for i in range(1, 6)]
        bp = axes[0, 0].boxplot(rank_data, labels=[f'Rank {i}' for i in range(1, 6)],
                               patch_artist=True, notch=True)
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#95E1D3']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        axes[0, 0].set_xlabel('Recommendation Rank', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Match Score', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('Score Distribution by Rank', fontsize=12, fontweight='bold')
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # Scatter: Component contribution vs Total Score
        top_5 = df[df['rank'] <= 5]
        axes[0, 1].scatter(top_5['skills_score'], top_5['total_score'], 
                         alpha=0.6, s=100, c=top_5['rank'], cmap='viridis', 
                         edgecolors='black', linewidth=0.5)
        axes[0, 1].set_xlabel('Skills Score', fontsize=11, fontweight='bold')
        axes[0, 1].set_ylabel('Total Match Score', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('Skills Score vs Total Score (Top-5)', 
                           fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(top_5['skills_score'], top_5['total_score'], 1)
        p = np.poly1d(z)
        axes[0, 1].plot(sorted(top_5['skills_score']), 
                       p(sorted(top_5['skills_score'])), 
                       "r--", alpha=0.8, linewidth=2)
        
        # Student-wise best scores
        best_matches = df.groupby('student_name')['total_score'].max().sort_values(ascending=False)
        axes[1, 0].barh(range(len(best_matches)), best_matches.values, 
                       color='teal', edgecolor='black', alpha=0.8)
        axes[1, 0].set_yticks(range(len(best_matches)))
        axes[1, 0].set_yticklabels(best_matches.index)
        axes[1, 0].set_xlabel('Best Match Score', fontsize=11, fontweight='bold')
        axes[1, 0].set_title('Highest Match Score per Student', 
                           fontsize=12, fontweight='bold')
        axes[1, 0].grid(axis='x', alpha=0.3)
        
        for i, v in enumerate(best_matches.values):
            axes[1, 0].text(v + 5, i, f'{v:.0f}', va='center', fontweight='bold')
        
        # Score range analysis
        score_ranges = pd.cut(df['total_score'], bins=[0, 100, 200, 300, 400, 500, 1000],
                             labels=['0-100', '100-200', '200-300', '300-400', '400-500', '500+'])
        range_counts = score_ranges.value_counts().sort_index()
        
        axes[1, 1].bar(range(len(range_counts)), range_counts.values,
                      color=['#d62728', '#ff7f0e', '#ffbb78', '#98df8a', '#2ca02c', '#1f77b4'],
                      edgecolor='black', alpha=0.8)
        axes[1, 1].set_xticks(range(len(range_counts)))
        axes[1, 1].set_xticklabels(range_counts.index, rotation=45)
        axes[1, 1].set_ylabel('Number of Recommendations', fontsize=11, fontweight='bold')
        axes[1, 1].set_title('Score Range Distribution', fontsize=12, fontweight='bold')
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(range_counts.values):
            axes[1, 1].text(i, v + 0.5, str(v), ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_matching_effectiveness(self, save_path='matching_effectiveness.png'):
        """Plot 6: GBHM Matching effectiveness metrics"""
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Top-N average scores
        top_ns = [1, 2, 3, 5, len(self.alumni_df)]
        avg_scores = []
        for n in top_ns:
            avg_score = df[df['rank'] <= n]['total_score'].mean()
            avg_scores.append(avg_score)
        
        axes[0, 0].plot(top_ns, avg_scores, marker='o', linewidth=2, 
                       markersize=10, color='purple')
        axes[0, 0].fill_between(top_ns, avg_scores, alpha=0.3, color='purple')
        axes[0, 0].set_xlabel('Top-N Recommendations', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Average Match Score', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('Average Score by Top-N', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        for i, (n, score) in enumerate(zip(top_ns, avg_scores)):
            axes[0, 0].text(n, score + 5, f'{score:.1f}', ha='center', fontweight='bold')
        
        # Coverage analysis
        thresholds = [0, 100, 200, 300, 400, 500]
        coverage = []
        for threshold in thresholds:
            students_with_match = df[df['total_score'] >= threshold]['student_id'].nunique()
            coverage_pct = students_with_match / len(self.student_df) * 100
            coverage.append(coverage_pct)
        
        axes[0, 1].plot(thresholds, coverage, marker='s', linewidth=2,
                       markersize=10, color='darkgreen')
        axes[0, 1].fill_between(thresholds, coverage, alpha=0.3, color='darkgreen')
        axes[0, 1].set_xlabel('Minimum Score Threshold', fontsize=11, fontweight='bold')
        axes[0, 1].set_ylabel('Student Coverage (%)', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('Student Coverage at Different Thresholds', 
                           fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=100, color='red', linestyle='--', alpha=0.5)
        
        # Component effectiveness
        component_cols = ['university_score', 'industry_score', 'degree_score',
                         'skills_score', 'interests_score', 'mentoring_score']
        component_names = ['University', 'Industry', 'Degree', 
                          'Skills', 'Interests', 'Mentoring']
        
        # Calculate how often each component contributes (>0)
        effectiveness = []
        for col in component_cols:
            contrib_count = (df[col] > 0).sum()
            effectiveness_pct = contrib_count / len(df) * 100
            effectiveness.append(effectiveness_pct)
        
        axes[1, 0].barh(component_names, effectiveness, 
                       color=plt.cm.Set3(np.linspace(0, 1, len(component_names))),
                       edgecolor='black', alpha=0.8)
        axes[1, 0].set_xlabel('Contribution Rate (%)', fontsize=11, fontweight='bold')
        axes[1, 0].set_title('Component Effectiveness (% of matches with contribution)', 
                           fontsize=12, fontweight='bold')
        axes[1, 0].grid(axis='x', alpha=0.3)
        
        for i, v in enumerate(effectiveness):
            axes[1, 0].text(v + 1, i, f'{v:.1f}%', va='center', fontweight='bold')
        
        # Cumulative score distribution
        sorted_scores = np.sort(df[df['rank'] <= 3]['total_score'].values)
        cumulative = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores) * 100
        
        axes[1, 1].plot(sorted_scores, cumulative, linewidth=2, color='darkblue')
        axes[1, 1].fill_between(sorted_scores, cumulative, alpha=0.3, color='darkblue')
        axes[1, 1].set_xlabel('Match Score', fontsize=11, fontweight='bold')
        axes[1, 1].set_ylabel('Cumulative Percentage', fontsize=11, fontweight='bold')
        axes[1, 1].set_title('Cumulative Distribution (Top-3 Recommendations)', 
                           fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].axhline(y=50, color='red', linestyle='--', alpha=0.5, label='Median')
        axes[1, 1].axvline(x=np.median(sorted_scores), color='green', 
                          linestyle='--', alpha=0.5)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def generate_summary_report(self, save_path='summary_report.txt'):
        """Generate text summary report"""
        if 'all_recommendations' not in self.results:
            self.generate_all_recommendations()
        
        df = self.results['all_recommendations']
        top_3 = df[df['rank'] <= 3]
        
        report = []
        report.append("="*80)
        report.append("GBHM ALGORITHM - EVALUATION REPORT")
        report.append("Graph-Based Hierarchical Matching System")
        report.append("="*80)
        report.append("")
        
        # System info
        report.append("SYSTEM INFORMATION")
        report.append("-"*80)
        report.append(f"Total Students: {len(self.student_df)}")
        report.append(f"Total Alumni: {len(self.alumni_df)}")
        report.append(f"Total Recommendations Generated: {len(df)}")
        report.append("")
        
        # Score statistics
        report.append("MATCH SCORE STATISTICS")
        report.append("-"*80)
        report.append(f"Overall Mean Score: {df['total_score'].mean():.2f} points")
        report.append(f"Overall Median Score: {df['total_score'].median():.2f} points")
        report.append(f"Overall Std Dev: {df['total_score'].std():.2f} points")
        report.append(f"Min Score: {df['total_score'].min():.2f} points")
        report.append(f"Max Score: {df['total_score'].max():.2f} points")
        report.append("")
        report.append(f"Top-3 Mean Score: {top_3['total_score'].mean():.2f} points")
        report.append(f"Top-3 Median Score: {top_3['total_score'].median():.2f} points")
        report.append(f"Top-3 Std Dev: {top_3['total_score'].std():.2f} points")
        report.append("")
        
        # Component analysis
        report.append("HIERARCHICAL COMPONENT CONTRIBUTIONS (Top-3 Avg)")
        report.append("-"*80)
        component_cols = ['university_score', 'industry_score', 'degree_score',
                         'skills_score', 'interests_score', 'mentoring_score',
                         'company_score', 'availability_score']
        component_names = ['University (L0)', 'Industry (L0)', 'Degree (L0)',
                          'Skills (L1)', 'Interests (L1)', 'Mentoring (L2)',
                          'Company (Add)', 'Availability (Add)']
        
        for col, name in zip(component_cols, component_names):
            avg = top_3[col].mean()
            contrib_pct = (top_3[col] > 0).sum() / len(top_3) * 100
            report.append(f"{name:25} {avg:8.2f} pts  (contributes in {contrib_pct:.1f}% of matches)")
        report.append("")
        
        # Student coverage
        report.append("STUDENT COVERAGE ANALYSIS")
        report.append("-"*80)
        for threshold in [100, 200, 300, 400, 500]:
            count = df[df['total_score'] >= threshold]['student_id'].nunique()
            percentage = count / len(self.student_df) * 100
            report.append(f"Students with score >= {threshold}: {count}/{len(self.student_df)} ({percentage:.1f}%)")
        report.append("")
        
        # Alumni distribution
        report.append("ALUMNI RECOMMENDATION FREQUENCY (Top-3)")
        report.append("-"*80)
        alumni_freq = top_3['alumni_name'].value_counts()
        for alumni, count in alumni_freq.items():
            report.append(f"{alumni:30} {count} times")
        report.append("")
        
        # Best matches per student
        report.append("BEST MATCH SCORES BY STUDENT")
        report.append("-"*80)
        best_matches = df.groupby('student_name').agg({
            'total_score': 'max',
            'alumni_name': lambda x: x.iloc[0]  # Top alumni
        })
        for student, row in best_matches.iterrows():
            report.append(f"{student:25} {row['total_score']:6.0f} pts  -> {row['alumni_name']}")
        report.append("")
        
        # Effectiveness metrics
        report.append("MATCHING EFFECTIVENESS")
        report.append("-"*80)
        for n in [1, 2, 3, 5]:
            avg = df[df['rank'] <= n]['total_score'].mean()
            report.append(f"Average score for Top-{n}: {avg:.2f} points")
        report.append("")
        
        report.append("="*80)
        report.append("END OF REPORT")
        report.append("="*80)
        
        # Save report
        report_text = "\n".join(report)
        with open(save_path, 'w') as f:
            f.write(report_text)
        
        print(f"✓ Saved: {save_path}")
        return report_text
    
    def generate_all_visualizations(self, output_dir='evaluation_results'):
        """Generate all evaluation visualizations at once"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*80)
        print("GENERATING GBHM EVALUATION VISUALIZATIONS")
        print("="*80 + "\n")
        
        print("Generating all recommendations...")
        self.generate_all_recommendations()
        print(f"✓ Generated {len(self.results['all_recommendations'])} recommendation records\n")
        
        print("Creating visualizations...")
        print("-"*80)
        
        self.plot_score_distribution(f'{output_dir}/1_score_distribution.png')
        self.plot_hierarchical_components(f'{output_dir}/2_hierarchical_components.png')
        self.plot_matching_levels_analysis(f'{output_dir}/3_matching_levels.png')
        self.plot_alumni_frequency(f'{output_dir}/4_alumni_frequency.png')
        self.plot_score_analysis(f'{output_dir}/5_score_analysis.png')
        self.plot_matching_effectiveness(f'{output_dir}/6_matching_effectiveness.png')
        self.generate_summary_report(f'{output_dir}/summary_report.txt')
        
        print("-"*80)
        print(f"\n✅ All visualizations saved to '{output_dir}/' directory")
        print("\nGenerated files:")
        print("  1. 1_score_distribution.png")
        print("  2. 2_hierarchical_components.png")
        print("  3. 3_matching_levels.png")
        print("  4. 4_alumni_frequency.png")
        print("  5. 5_score_analysis.png")
        print("  6. 6_matching_effectiveness.png")
        print("  7. summary_report.txt")
        print("\n" + "="*80)