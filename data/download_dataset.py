#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集下载脚本
用于将 OpenML 数据集下载到本地存储
"""

import os
import pandas as pd
from sklearn.datasets import fetch_openml

def download_german_credit(output_dir='data'):
    """
    下载 German Credit Data 数据集到本地
    
    Args:
        output_dir: 输出目录
    """
    print("正在下载 German Credit Data 数据集...")
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 从 OpenML 获取数据
    data = fetch_openml(name='credit-g', version=1, as_frame=True, parser='auto')
    df = data.frame
    
    # 保存到 CSV 文件
    output_path = os.path.join(output_dir, 'german_credit.csv')
    df.to_csv(output_path, index=False, encoding='utf-8')
    
    print(f"数据集已保存到: {output_path}")
    print(f"样本数: {len(df)}")
    print(f"特征数: {len(df.columns) - 1}")  # 减去目标变量
    print(f"目标变量: class (good/bad)")
    
    return output_path

def download_adult_income(output_dir='data'):
    """
    下载 Adult Income 数据集到本地
    
    Args:
        output_dir: 输出目录
    """
    print("正在下载 Adult Income 数据集...")
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 从 OpenML 获取数据
    data = fetch_openml(name='adult', version=2, as_frame=True, parser='auto')
    df = data.frame
    
    # 保存到 CSV 文件
    output_path = os.path.join(output_dir, 'adult_income.csv')
    df.to_csv(output_path, index=False, encoding='utf-8')
    
    print(f"数据集已保存到: {output_path}")
    print(f"样本数: {len(df)}")
    print(f"特征数: {len(df.columns) - 1}")  # 减去目标变量
    print(f"目标变量: class (>50K, <=50K)")
    
    return output_path

def main():
    """
    主函数
    """
    print("=== 数据集下载工具 ===")
    print("自动下载所有数据集...")
    
    # 自动下载所有数据集
    download_german_credit()
    print("\n" + "="*50 + "\n")
    download_adult_income()
    
    print("\n下载完成！")

if __name__ == '__main__':
    main()
