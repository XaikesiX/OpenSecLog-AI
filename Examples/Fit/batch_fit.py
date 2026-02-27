#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Batch processing script for processing all txt data files in the Fit folder
Calls functions from fit_spectrum.py and saves results to a summary file
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.optimize import curve_fit
from scipy.special import voigt_profile as scipy_voigt

# Add MATS library path
sys.path.insert(0, os.path.abspath('../..'))

# Import functions from fit_spectrum.py
from fit_spectrum import (
    read_data_file, fit_with_mats, fit_with_models, 
    gaussian_profile, lorentzian_profile, voigt_profile, 
    galatry_profile, sd_voigt_profile, ht_profile
)

def process_file(file_path, output_dir='results'):
    """
    Process a single data file
    """
    print(f"Processing file: {file_path}")
    
    # Create output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Get file name (without path and extension)
    file_name = os.path.basename(file_path)
    file_base = os.path.splitext(file_name)[0]
    
    # Read data
    wavenumber, absorbance = read_data_file(file_path)
    
    # Fit using MATS library models
    print("  Fitting data using MATS library...")
    mats_results = {}
    
    for line_model in ['VP', 'SDVP', 'NGP', 'SDNGP', 'HTP']:
        print(f"  Fitting line profile model: {line_model}")
        try:
            result = fit_with_mats(wavenumber, absorbance, line_model=line_model)
            mats_results[line_model] = result
        except Exception as e:
            print(f"  Fitting failed: {e}")
            mats_results[line_model] = None
    
    # Fit using simple model functions
    print("  Fitting data using simple model functions...")
    model_results = fit_with_models(wavenumber, absorbance)
    
    # Plot fitting results
    plt.figure(figsize=(12, 12))
    
    # Plot original data and MATS fitting results
    plt.subplot(311)
    plt.plot(wavenumber, absorbance, 'k-', label='Original Data')
    
    colors = {'VP': 'r', 'SDVP': 'g', 'NGP': 'b', 'SDNGP': 'm', 'HTP': 'c'}
    for model_name, result in mats_results.items():
        if result is not None:
            plt.plot(wavenumber, result['model'], colors[model_name]+'-', label=f'MATS {model_name}')
    
    plt.xlabel('Wavenumber (cm$^{-1}$)')
    plt.ylabel('Absorbance')
    plt.legend()
    plt.title(f'MATS Library Fitting Results - {file_base}')
    
    # Plot original data and simple model fitting results
    plt.subplot(312)
    plt.plot(wavenumber, absorbance, 'k-', label='Original Data')
    
    colors = {'Gaussian': 'y', 'Lorentzian': 'orange', 'Voigt': 'r', 'Galatry': 'g', 'SD-Voigt': 'b', 'HT': 'c'}
    for model_name, result in model_results.items():
        if result is not None:
            plt.plot(wavenumber, result['model'], colors.get(model_name, 'purple')+'-', label=model_name)
    
    plt.xlabel('Wavenumber (cm$^{-1}$)')
    plt.ylabel('Absorbance')
    plt.legend()
    plt.title(f'Simple Model Fitting Results - {file_base}')
    
    # Plot residuals
    plt.subplot(313)
    
    # Calculate and plot residuals for MATS models
    for model_name, result in mats_results.items():
        if result is not None:
            residuals = absorbance - result['model']
            plt.plot(wavenumber, residuals, colors[model_name]+'-', label=f'MATS {model_name} Residual')
    
    # Calculate and plot residuals for simple models
    for model_name, result in model_results.items():
        if result is not None:
            residuals = absorbance - result['model']
            plt.plot(wavenumber, residuals, colors.get(model_name, 'purple')+'-', label=f'{model_name} Residual')
    
    plt.axhline(y=0, color='k', linestyle='--')
    plt.xlabel('Wavenumber (cm$^{-1}$)')
    plt.ylabel('Residual')
    plt.legend()
    plt.title(f'Fitting Residual Analysis - {file_base}')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{file_base}_fit_results.png'), dpi=300)
    plt.close()
    
    # Save fitting results to CSV file
    save_results_to_csv(mats_results, model_results, file_base, output_dir, absorbance)
    
    # Return fitting results summary
    summary = {
        'file_name': file_base,
        'mats_results': mats_results,
        'model_results': model_results
    }
    
    return summary

def save_results_to_csv(mats_results, model_results, file_base, output_dir, absorbance):
    """
    Save fitting results to CSV file
    """
    # MATS fitting results
    mats_data = []
    for model_name, result in mats_results.items():
        if result is not None:
            # Calculate fit quality metrics
            residuals = absorbance - result['model']
            rmse = np.sqrt(np.mean(residuals**2))
            ss_total = np.sum((absorbance - np.mean(absorbance))**2)
            ss_residual = np.sum(residuals**2)
            r_squared = 1 - (ss_residual / ss_total)
            
            row = {
                'File': file_base,
                'Model': f'MATS-{model_name}',
                'Line Center (cm^-1)': result['line_center'],
                'Line Strength (cm^-1/(molecule·cm^-2))': result['line_strength'],
                'Air-broadening Coef. (cm^-1/atm)': result['gamma0'],
                'RMSE': rmse,
                'R-squared': r_squared
            }
            
            if 'gamma2' in result:
                row['Speed-dependent Broadening'] = result['gamma2']
            
            if 'delta2' in result:
                row['Speed-dependent Shift'] = result['delta2']
            
            if 'nuVC' in result:
                row['Dicke Narrowing (cm^-1/atm)'] = result['nuVC']
            
            if 'eta' in result:
                row['Correlation Parameter'] = result['eta']
            
            mats_data.append(row)
    
    # Simple model fitting results
    model_data = []
    for model_name, result in model_results.items():
        if result is not None:
            # Calculate fit quality metrics
            residuals = absorbance - result['model']
            rmse = np.sqrt(np.mean(residuals**2))
            ss_total = np.sum((absorbance - np.mean(absorbance))**2)
            ss_residual = np.sum(residuals**2)
            r_squared = 1 - (ss_residual / ss_total)
            
            if model_name == 'Gaussian':
                row = {
                    'File': file_base,
                    'Model': model_name,
                    'Line Center (cm^-1)': result['params'][0],
                    'Line Strength': result['params'][1],
                    'Gaussian Half-width (cm^-1)': result['params'][2],
                    'RMSE': rmse,
                    'R-squared': r_squared
                }
            elif model_name == 'Lorentzian':
                row = {
                    'File': file_base,
                    'Model': model_name,
                    'Line Center (cm^-1)': result['params'][0],
                    'Line Strength': result['params'][1],
                    'Lorentzian Half-width (cm^-1)': result['params'][2],
                    'RMSE': rmse,
                    'R-squared': r_squared
                }
            elif model_name == 'Voigt':
                row = {
                    'File': file_base,
                    'Model': model_name,
                    'Line Center (cm^-1)': result['params'][0],
                    'Line Strength': result['params'][1],
                    'Lorentzian Half-width (cm^-1)': result['params'][2],
                    'Gaussian Half-width (cm^-1)': result['params'][3],
                    'RMSE': rmse,
                    'R-squared': r_squared
                }
            elif model_name == 'Galatry':
                row = {
                    'File': file_base,
                    'Model': model_name,
                    'Line Center (cm^-1)': result['params'][0],
                    'Line Strength': result['params'][1],
                    'Lorentzian Half-width (cm^-1)': result['params'][2],
                    'Gaussian Half-width (cm^-1)': result['params'][3],
                    'Dicke Narrowing': result['params'][4],
                    'RMSE': rmse,
                    'R-squared': r_squared
                }
            elif model_name == 'SD-Voigt':
                row = {
                    'File': file_base,
                    'Model': model_name,
                    'Line Center (cm^-1)': result['params'][0],
                    'Line Strength': result['params'][1],
                    'Lorentzian Half-width (cm^-1)': result['params'][2],
                    'Gaussian Half-width (cm^-1)': result['params'][3],
                    'Speed-dependent Broadening': result['params'][4],
                    'Speed-dependent Shift': result['params'][5],
                    'RMSE': rmse,
                    'R-squared': r_squared
                }
            elif model_name == 'HT':
                row = {
                    'File': file_base,
                    'Model': model_name,
                    'Line Center (cm^-1)': result['params'][0],
                    'Line Strength': result['params'][1],
                    'Lorentzian Half-width (cm^-1)': result['params'][2],
                    'Gaussian Half-width (cm^-1)': result['params'][3],
                    'Speed-dependent Broadening': result['params'][4],
                    'Speed-dependent Shift': result['params'][5],
                    'Dicke Narrowing (cm^-1/atm)': result['params'][6],
                    'Correlation Parameter': result['params'][7],
                    'RMSE': rmse,
                    'R-squared': r_squared
                }
            
            model_data.append(row)
    
    # Merge data
    all_data = mats_data + model_data
    
    # Save to CSV
    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(output_dir, f'{file_base}_fit_results.csv'), index=False)
    print(f"  Fitting results saved to {os.path.join(output_dir, f'{file_base}_fit_results.csv')}")

def main():
    # Set output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results_{timestamp}"
    
    # Get all txt files
    data_files = glob.glob("*.txt")
    
    if not data_files:
        print("No txt data files found!")
        return
    
    print(f"Found {len(data_files)} data files")
    
    # Process all files
    all_results = []
    for file_path in data_files:
        summary = process_file(file_path, output_dir)
        all_results.append(summary)
    
    # Create summary report
    create_summary_report(all_results, output_dir)
    
    print(f"\nAll results saved to {output_dir} directory")

def create_summary_report(all_results, output_dir):
    """
    Create summary report
    """
    # Create summary CSV files
    all_mats_data = []
    all_model_data = []
    
    for result in all_results:
        file_base = result['file_name']
        
        # MATS fitting results
        for model_name, model_result in result['mats_results'].items():
            if model_result is not None:
                row = {
                    'File': file_base,
                    'Model': f'MATS-{model_name}',
                    'Line Center (cm^-1)': model_result['line_center'],
                    'Line Strength (cm^-1/(molecule·cm^-2))': model_result['line_strength'],
                    'Air-broadening Coef. (cm^-1/atm)': model_result['gamma0']
                }
                
                if 'gamma2' in model_result:
                    row['Speed-dependent Broadening'] = model_result['gamma2']
                
                if 'delta2' in model_result:
                    row['Speed-dependent Shift'] = model_result['delta2']
                
                if 'nuVC' in model_result:
                    row['Dicke Narrowing (cm^-1/atm)'] = model_result['nuVC']
                
                if 'eta' in model_result:
                    row['Correlation Parameter'] = model_result['eta']
                
                all_mats_data.append(row)
        
        # Simple model fitting results
        for model_name, model_result in result['model_results'].items():
            if model_result is not None:
                if model_name == 'Gaussian':
                    row = {
                        'File': file_base,
                        'Model': model_name,
                        'Line Center (cm^-1)': model_result['params'][0],
                        'Line Strength': model_result['params'][1],
                        'Gaussian Half-width (cm^-1)': model_result['params'][2]
                    }
                elif model_name == 'Lorentzian':
                    row = {
                        'File': file_base,
                        'Model': model_name,
                        'Line Center (cm^-1)': model_result['params'][0],
                        'Line Strength': model_result['params'][1],
                        'Lorentzian Half-width (cm^-1)': model_result['params'][2]
                    }
                elif model_name == 'Voigt':
                    row = {
                        'File': file_base,
                        'Model': model_name,
                        'Line Center (cm^-1)': model_result['params'][0],
                        'Line Strength': model_result['params'][1],
                        'Lorentzian Half-width (cm^-1)': model_result['params'][2],
                        'Gaussian Half-width (cm^-1)': model_result['params'][3]
                    }
                elif model_name == 'Galatry':
                    row = {
                        'File': file_base,
                        'Model': model_name,
                        'Line Center (cm^-1)': model_result['params'][0],
                        'Line Strength': model_result['params'][1],
                        'Lorentzian Half-width (cm^-1)': model_result['params'][2],
                        'Gaussian Half-width (cm^-1)': model_result['params'][3],
                        'Dicke Narrowing': model_result['params'][4]
                    }
                elif model_name == 'SD-Voigt':
                    row = {
                        'File': file_base,
                        'Model': model_name,
                        'Line Center (cm^-1)': model_result['params'][0],
                        'Line Strength': model_result['params'][1],
                        'Lorentzian Half-width (cm^-1)': model_result['params'][2],
                        'Gaussian Half-width (cm^-1)': model_result['params'][3],
                        'Speed-dependent Broadening': model_result['params'][4],
                        'Speed-dependent Shift': model_result['params'][5]
                    }
                elif model_name == 'HT':
                    row = {
                        'File': file_base,
                        'Model': model_name,
                        'Line Center (cm^-1)': model_result['params'][0],
                        'Line Strength': model_result['params'][1],
                        'Lorentzian Half-width (cm^-1)': model_result['params'][2],
                        'Gaussian Half-width (cm^-1)': model_result['params'][3],
                        'Speed-dependent Broadening': model_result['params'][4],
                        'Speed-dependent Shift': model_result['params'][5],
                        'Dicke Narrowing (cm^-1/atm)': model_result['params'][6],
                        'Correlation Parameter': model_result['params'][7]
                    }
                
                all_model_data.append(row)
    
    # Save MATS fitting results summary
    if all_mats_data:
        df_mats = pd.DataFrame(all_mats_data)
        df_mats.to_csv(os.path.join(output_dir, 'summary_mats_results.csv'), index=False)
    
    # Save simple model fitting results summary
    if all_model_data:
        df_model = pd.DataFrame(all_model_data)
        df_model.to_csv(os.path.join(output_dir, 'summary_model_results.csv'), index=False)
    
    # Merge all results
    all_data = all_mats_data + all_model_data
    if all_data:
        df_all = pd.DataFrame(all_data)
        df_all.to_csv(os.path.join(output_dir, 'summary_all_results.csv'), index=False)
    
    print(f"Summary report saved to {output_dir} directory")

if __name__ == "__main__":
    main() 