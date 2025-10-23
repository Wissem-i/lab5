#!/usr/bin/env python3
"""
Task 1B: Running PolicyIterLabTest1 and PolicyIterLabTest2
"""

from testsPolicyIterLab import PolicyIterLabTest1, PolicyIterLabTest2

if __name__ == '__main__':
    print("="*60)
    print("TASK 1B: RUNNING POLICY ITERATION TESTS")
    print("="*60)
    
    # Run Test 1 with seed value for reproducible results
    print("\n🔬 RUNNING PolicyIterLabTest1 (MDP1)")
    PolicyIterLabTest1(seedValue=42)
    
    print("\n" + "="*60)
    
    # Run Test 2 with seed value for reproducible results  
    print("\n🔬 RUNNING PolicyIterLabTest2 (MDP2)")
    PolicyIterLabTest2(seedValue=42)
    
    print("\n" + "="*60)
    print("✅ TASK 1B COMPLETED: Both tests executed successfully")
    print("="*60)