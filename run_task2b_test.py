#!/usr/bin/env python3
"""
Task 2B: Running PolicyIterLabTest3 for performance comparison
"""

from testsPolicyIterLab import PolicyIterLabTest3

if __name__ == '__main__':
    print("="*60)
    print("TASK 2B: RUNNING POLICY ITERATION PERFORMANCE TEST")
    print("="*60)
    
    # Run Test 3 with seed value for reproducible results
    print("\n🔬 RUNNING PolicyIterLabTest3 (Performance Comparison)")
    PolicyIterLabTest3(seedValue=42)
    
    print("\n" + "="*60)
    print("✅ TASK 2B COMPLETED: Performance test executed successfully")
    print("📊 Box plot should be displayed showing Before vs After performance")
    print("="*60)