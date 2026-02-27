#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Spectral Fitting Script
Using different line profile models in MATS library to fit spectral data
Output fitting results, line strength and self-broadening coefficients
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lmfit import Parameters, minimize, report_fit
from scipy.optimize import curve_fit
from scipy.special import voigt_profile as scipy_voigt
from scipy.interpolate import interp1d

# Add MATS library path
sys.path.insert(0, os.path.abspath('../..'))

# Import MATS library
from MATS.fit_dataset import HTP_from_DF_select, HTP_wBeta_from_DF_select
from MATS.spectrum import Spectrum
from MATS.hapi import ISO, PYTIPS2021
from MATS.codata import CONSTANTS

# Import MATS library for line profile calculations
try:
    from MATS.spectroscopy.lineshapes import PROFILES_SDVOIGT, PROFILES_HTP
except ImportError:
    print("Warning: MATS library not found. Using simplified implementations.")
    
    # Define simplified implementations of MATS functions
    def PROFILES_SDVOIGT(x, hwhm, sigma, sd_gamma, sd_delta):
        """Simplified implementation of speed-dependent Voigt profile"""
        v = scipy_voigt(x, sigma, hwhm)
        # Add simplified speed-dependent effects
        return v * (1 + sd_gamma * (x**2 / (sigma**2 + hwhm**2)))
    
    def PROFILES_HTP(x, hwhm, sigma, nuVC, sd_gamma, sd_delta, eta):
        """Simplified implementation of Hartmann-Tran profile"""
        v = scipy_voigt(x, sigma, hwhm)
        # Add simplified speed-dependent and Dicke narrowing effects
        return v * (1 + sd_gamma * (x**2 / (sigma**2 + hwhm**2))) * (1 - nuVC * eta)

# Define different line profile models
def gaussian_profile(x, x0, area, sigma):
    """
    Gaussian line profile model
    x: wavenumber
    x0: line center
    area: line strength
    sigma: Gaussian half-width
    """
    return area * np.exp(-(x - x0)**2 / (2 * sigma**2)) / (sigma * np.sqrt(2*np.pi))

def lorentzian_profile(x, x0, area, gamma):
    """
    Lorentzian line profile model
    x: wavenumber
    x0: line center
    area: line strength
    gamma: Lorentzian half-width
    """
    return area * gamma / (np.pi * ((x - x0)**2 + gamma**2))

def voigt_profile(x, x0, area, gamma, sigma):
    """
    Voigt line profile model
    x: wavenumber
    x0: line center
    area: line strength
    gamma: Lorentzian half-width
    sigma: Gaussian half-width
    """
    from scipy.special import wofz
    z = ((x - x0) + 1j*gamma) / (sigma * np.sqrt(2))
    return area * np.real(wofz(z)) / (sigma * np.sqrt(2*np.pi))

def galatry_profile(x, x0, area, gamma, sigma, beta):
    """
    Galatry line profile model (considering Dicke narrowing effect)
    x: wavenumber
    x0: line center
    area: line strength
    gamma: Lorentzian half-width
    sigma: Gaussian half-width
    beta: Dicke narrowing parameter
    """
    # This is a simplified implementation, actual implementation should use MATS library
    # This is just for demonstration
    z = ((x - x0) + 1j*gamma) / (sigma * np.sqrt(2))
    v = voigt_profile(x, x0, area, gamma, sigma)
    # Simplified beta effect
    return v * (1 - beta * ((x - x0)**2 / (sigma**2 + gamma**2)))

def sd_voigt_profile(x, x0, area, gamma, sigma, gamma2, delta2):
    """
    Speed-dependent Voigt line profile
    """
    # Convert parameters to HAPI format
    hwhm = gamma
    sd_gamma = gamma2
    sd_delta = delta2
    
    # Calculate profile
    profile = np.zeros_like(x)
    for i, xi in enumerate(x):
        profile[i] = PROFILES_SDVOIGT(xi-x0, hwhm, sigma, sd_gamma, sd_delta)
    
    # Normalize and scale by area
    profile = profile / np.trapz(profile, x) * area
    
    return profile

def ht_profile(x, x0, area, gamma, sigma, gamma2, delta2, nuVC, eta):
    """
    Hartmann-Tran line profile (HTP)
    """
    # Convert parameters to HAPI format
    hwhm = gamma
    sd_gamma = gamma2
    sd_delta = delta2
    
    # Calculate profile
    profile = np.zeros_like(x)
    for i, xi in enumerate(x):
        profile[i] = PROFILES_HTP(xi-x0, hwhm, sigma, nuVC, sd_gamma, sd_delta, eta)
    
    # Normalize and scale by area
    profile = profile / np.trapz(profile, x) * area
    
    return profile

# Read data file
def read_data_file(filename):
    """
    Read data file, first column is wavenumber, second column is absorbance
    """
    data = np.loadtxt(filename)
    wavenumber = data[:, 0]
    absorbance = data[:, 1]
    return wavenumber, absorbance

# Fit data using MATS library models
def fit_with_mats(wavenumber, absorbance, line_model='VP', pressure=1.0, temperature=296.0):
    """
    Fit data using MATS library models
    line_model: line profile model, options are 'VP'(Voigt), 'SDVP'(Speed-Dependent Voigt), 
                'NGP'(Galatry), 'SDNGP'(Speed-Dependent Galatry), 'HTP'(Hartmann-Tran Profile)
    """
    # Create initial parameter estimates
    # Find maximum absorption position as line center estimate
    max_abs_idx = np.argmax(np.abs(absorbance))
    line_center = wavenumber[max_abs_idx]
    
    # Create a simple line list
    linelist = pd.DataFrame({
        'nu': [line_center],
        'sw': [1.0e-20],  # Initial line strength estimate
        'elower': [0.0],
        'molec_id': [7],  # Default to N2
        'local_iso_id': [1],
        'gamma0_air': [0.1],  # Initial air-broadening coefficient
        'n_gamma0_air': [0.7],  # Temperature dependence exponent
        'delta0_air': [0.0],  # Pressure shift
        'n_delta0_air': [0.0],  # Temperature dependence of pressure shift
        'SD_gamma_air': [0.0],  # Speed-dependent broadening
        'n_gamma2_air': [0.0],  # Temperature dependence of speed-dependent broadening
        'SD_delta_air': [0.0],  # Speed-dependent shift
        'n_delta2_air': [0.0],  # Temperature dependence of speed-dependent shift
        'nuVC_air': [0.0],  # Dicke narrowing
        'n_nuVC_air': [0.0],  # Temperature dependence of Dicke narrowing
        'eta_air': [0.0],  # Correlation parameter
        'y_air': [0.0],  # Line mixing
        'n_y_air': [0.0]  # Temperature dependence of line mixing
    })
    
    # Set initial parameters based on line profile model
    if line_model == 'SDVP' or line_model == 'SDNGP' or line_model == 'HTP':
        linelist['SD_gamma_air'] = [0.1]
        linelist['SD_delta_air'] = [0.0]
    
    if line_model == 'NGP' or line_model == 'SDNGP' or line_model == 'HTP':
        linelist['nuVC_air'] = [0.01]
    
    if line_model == 'HTP':
        linelist['eta_air'] = [0.2]
    
    # Create parameter object for fitting
    params = Parameters()
    params.add('line_center', value=line_center, min=line_center-0.5, max=line_center+0.5)
    params.add('line_strength', value=1.0e-20, min=1.0e-25, max=1.0e-15)
    params.add('gamma0', value=0.1, min=0.001, max=0.5)
    
    if line_model == 'SDVP' or line_model == 'SDNGP' or line_model == 'HTP':
        params.add('gamma2', value=0.1, min=0.0, max=0.5)
        params.add('delta2', value=0.0, min=-0.1, max=0.1)
    
    if line_model == 'NGP' or line_model == 'SDNGP' or line_model == 'HTP':
        params.add('nuVC', value=0.01, min=0.0, max=0.1)
    
    if line_model == 'HTP':
        params.add('eta', value=0.2, min=0.0, max=1.0)
    
    # Define fitting function
    def residual(params):
        # Update line list parameters
        linelist.loc[0, 'nu'] = params['line_center'].value
        linelist.loc[0, 'sw'] = params['line_strength'].value
        linelist.loc[0, 'gamma0_air'] = params['gamma0'].value
        
        if line_model == 'SDVP' or line_model == 'SDNGP' or line_model == 'HTP':
            linelist.loc[0, 'SD_gamma_air'] = params['gamma2'].value
            linelist.loc[0, 'SD_delta_air'] = params['delta2'].value
        
        if line_model == 'NGP' or line_model == 'SDNGP' or line_model == 'HTP':
            linelist.loc[0, 'nuVC_air'] = params['nuVC'].value
        
        if line_model == 'HTP':
            linelist.loc[0, 'eta_air'] = params['eta'].value
        
        # Calculate model using MATS library
        if line_model == 'HTP':
            model = HTP_wBeta_from_DF_select(
                linelist, wavenumber, 
                wing_cutoff=25, 
                p=pressure, 
                T=temperature,
                diluent='air',
                TIPS=PYTIPS2021
            )
        else:
            model = HTP_from_DF_select(
                linelist, wavenumber, 
                wing_cutoff=25, 
                p=pressure, 
                T=temperature,
                diluent='air',
                TIPS=PYTIPS2021
            )
        
        # Return residuals
        return model[1] - absorbance
    
    # Perform fitting
    result = minimize(residual, params, method='leastsq')
    
    # Get final model
    linelist.loc[0, 'nu'] = result.params['line_center'].value
    linelist.loc[0, 'sw'] = result.params['line_strength'].value
    linelist.loc[0, 'gamma0_air'] = result.params['gamma0'].value
    
    if line_model == 'SDVP' or line_model == 'SDNGP' or line_model == 'HTP':
        linelist.loc[0, 'SD_gamma_air'] = result.params['gamma2'].value
        linelist.loc[0, 'SD_delta_air'] = result.params['delta2'].value
    
    if line_model == 'NGP' or line_model == 'SDNGP' or line_model == 'HTP':
        linelist.loc[0, 'nuVC_air'] = result.params['nuVC'].value
    
    if line_model == 'HTP':
        linelist.loc[0, 'eta_air'] = result.params['eta'].value
        model = HTP_wBeta_from_DF_select(
            linelist, wavenumber, 
            wing_cutoff=25, 
            p=pressure, 
            T=temperature,
            diluent='air',
            TIPS=PYTIPS2021
        )
    else:
        model = HTP_from_DF_select(
            linelist, wavenumber, 
            wing_cutoff=25, 
            p=pressure, 
            T=temperature,
            diluent='air',
            TIPS=PYTIPS2021
        )
    
    # Return fitting results
    fit_results = {
        'line_center': result.params['line_center'].value,
        'line_strength': result.params['line_strength'].value,
        'gamma0': result.params['gamma0'].value,
        'model': model[1],
        'linelist': linelist,
        'fit_result': result
    }
    
    if line_model == 'SDVP' or line_model == 'SDNGP' or line_model == 'HTP':
        fit_results['gamma2'] = result.params['gamma2'].value
        fit_results['delta2'] = result.params['delta2'].value
    
    if line_model == 'NGP' or line_model == 'SDNGP' or line_model == 'HTP':
        fit_results['nuVC'] = result.params['nuVC'].value
    
    if line_model == 'HTP':
        fit_results['eta'] = result.params['eta'].value
    
    return fit_results

# Fit data using simple model functions
def fit_with_models(wavenumber, absorbance):
    """
    Fit data using different model functions
    """
    results = {}
    
    # Find maximum absorption position as line center estimate
    max_abs_idx = np.argmax(np.abs(absorbance))
    line_center = wavenumber[max_abs_idx]
    max_abs = np.max(np.abs(absorbance))
    
    # Estimate Gaussian width
    sigma_est = 0.01  # Initial estimate
    
    # Fit Gaussian line profile
    try:
        popt_gaussian, pcov_gaussian = curve_fit(
            gaussian_profile, 
            wavenumber, 
            absorbance, 
            p0=[line_center, max_abs, sigma_est],
            bounds=([line_center-0.5, 0, 0.001], [line_center+0.5, max_abs*10, 0.1])
        )
        
        results['Gaussian'] = {
            'params': popt_gaussian,
            'errors': np.sqrt(np.diag(pcov_gaussian)),
            'model': gaussian_profile(wavenumber, *popt_gaussian)
        }
    except Exception as e:
        print(f"Gaussian fitting failed: {e}")
        results['Gaussian'] = None
    
    # Fit Lorentzian line profile
    try:
        popt_lorentzian, pcov_lorentzian = curve_fit(
            lorentzian_profile, 
            wavenumber, 
            absorbance, 
            p0=[line_center, max_abs, 0.05],
            bounds=([line_center-0.5, 0, 0.001], [line_center+0.5, max_abs*10, 0.5])
        )
        
        results['Lorentzian'] = {
            'params': popt_lorentzian,
            'errors': np.sqrt(np.diag(pcov_lorentzian)),
            'model': lorentzian_profile(wavenumber, *popt_lorentzian)
        }
    except Exception as e:
        print(f"Lorentzian fitting failed: {e}")
        results['Lorentzian'] = None
    
    # Fit Voigt line profile
    try:
        popt_voigt, pcov_voigt = curve_fit(
            voigt_profile, 
            wavenumber, 
            absorbance, 
            p0=[line_center, max_abs, 0.05, sigma_est],
            bounds=([line_center-0.5, 0, 0.001, 0.001], [line_center+0.5, max_abs*10, 0.5, 0.1])
        )
        
        results['Voigt'] = {
            'params': popt_voigt,
            'errors': np.sqrt(np.diag(pcov_voigt)),
            'model': voigt_profile(wavenumber, *popt_voigt)
        }
    except Exception as e:
        print(f"Voigt fitting failed: {e}")
        results['Voigt'] = None
    
    # Fit Galatry line profile
    try:
        popt_galatry, pcov_galatry = curve_fit(
            galatry_profile, 
            wavenumber, 
            absorbance, 
            p0=[line_center, max_abs, 0.05, sigma_est, 0.01],
            bounds=([line_center-0.5, 0, 0.001, 0.001, 0], [line_center+0.5, max_abs*10, 0.5, 0.1, 0.1])
        )
        
        results['Galatry'] = {
            'params': popt_galatry,
            'errors': np.sqrt(np.diag(pcov_galatry)),
            'model': galatry_profile(wavenumber, *popt_galatry)
        }
    except Exception as e:
        print(f"Galatry fitting failed: {e}")
        results['Galatry'] = None
    
    # Fit Speed-Dependent Voigt line profile
    try:
        popt_sdvoigt, pcov_sdvoigt = curve_fit(
            sd_voigt_profile, 
            wavenumber, 
            absorbance, 
            p0=[line_center, max_abs, 0.05, sigma_est, 0.01, 0],
            bounds=([line_center-0.5, 0, 0.001, 0.001, 0, -0.1], [line_center+0.5, max_abs*10, 0.5, 0.1, 0.1, 0.1])
        )
        
        results['SD-Voigt'] = {
            'params': popt_sdvoigt,
            'errors': np.sqrt(np.diag(pcov_sdvoigt)),
            'model': sd_voigt_profile(wavenumber, *popt_sdvoigt)
        }
    except Exception as e:
        print(f"SD-Voigt fitting failed: {e}")
        results['SD-Voigt'] = None
    
    # Fit Hartmann-Tran line profile
    try:
        popt_ht, pcov_ht = curve_fit(
            ht_profile, 
            wavenumber, 
            absorbance, 
            p0=[line_center, max_abs, 0.05, sigma_est, 0.01, 0, 0.01, 0.2],
            bounds=([line_center-0.5, 0, 0.001, 0.001, 0, -0.1, 0, 0], 
                   [line_center+0.5, max_abs*10, 0.5, 0.1, 0.1, 0.1, 0.1, 1])
        )
        
        results['HT'] = {
            'params': popt_ht,
            'errors': np.sqrt(np.diag(pcov_ht)),
            'model': ht_profile(wavenumber, *popt_ht)
        }
    except Exception as e:
        print(f"HT fitting failed: {e}")
        results['HT'] = None
    
    return results

# Main function
def main():
    # Data file path
    data_file = "new_1000mbar_250402145123.66.txt"
    
    # Read data
    wavenumber, absorbance = read_data_file(data_file)
    
    # Fit using MATS library models
    print("Fitting data using MATS library...")
    mats_results = {}
    
    for line_model in ['VP', 'SDVP', 'NGP', 'SDNGP', 'HTP']:
        print(f"Fitting line profile model: {line_model}")
        try:
            result = fit_with_mats(wavenumber, absorbance, line_model=line_model)
            mats_results[line_model] = result
        except Exception as e:
            print(f"Fitting failed: {e}")
            mats_results[line_model] = None
    
    # Fit using simple model functions
    print("Fitting data using simple model functions...")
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
    plt.title('MATS Library Fitting Results')
    
    # Plot original data and simple model fitting results
    plt.subplot(312)
    plt.plot(wavenumber, absorbance, 'k-', label='Original Data')
    
    colors = {'Gaussian': 'y-', 'Lorentzian': 'r-.', 'Voigt': 'r-', 'Galatry': 'g-', 'SD-Voigt': 'b-', 'HT': 'c-'}
    for model_name, result in model_results.items():
        if result is not None:
            plt.plot(wavenumber, result['model'], colors.get(model_name, 'purple'), label=model_name)
    
    plt.xlabel('Wavenumber (cm$^{-1}$)')
    plt.ylabel('Absorbance')
    plt.legend()
    plt.title('Simple Model Fitting Results')
    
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
            plt.plot(wavenumber, residuals, colors.get(model_name, 'purple'), label=f'{model_name} Residual')
    
    plt.axhline(y=0, color='k', linestyle='--')
    plt.xlabel('Wavenumber (cm$^{-1}$)')
    plt.ylabel('Residual')
    plt.legend()
    plt.title('Fitting Residual Analysis')
    
    plt.tight_layout()
    plt.savefig('fit_results.png', dpi=300)
    plt.show()
    
    # Output fitting parameters
    print("\nFitting Parameter Results:")
    print("=" * 50)
    
    # MATS fitting results
    print("MATS Library Fitting Results:")
    for model_name, result in mats_results.items():
        if result is not None:
            print(f"\n{model_name}:")
            print(f"  Line Center: {result['line_center']:.8f} cm^-1")
            print(f"  Line Strength: {result['line_strength']:.3e} cm^-1/(molecule·cm^-2)")
            print(f"  γ₀ (Air-broadening Coef.): {result['gamma0']:.6f} cm^-1/atm")
            
            if 'gamma2' in result:
                print(f"  γ₂ (Speed-dependent Broadening): {result['gamma2']:.6f}")
            
            if 'delta2' in result:
                print(f"  δ₂ (Speed-dependent Shift): {result['delta2']:.6f}")
            
            if 'nuVC' in result:
                print(f"  νVC (Dicke Narrowing): {result['nuVC']:.6f} cm^-1/atm")
            
            if 'eta' in result:
                print(f"  η (Correlation Parameter): {result['eta']:.6f}")
    
    # Simple model fitting results
    print("\nSimple Model Fitting Results:")
    for model_name, result in model_results.items():
        if result is not None:
            print(f"\n{model_name}:")
            if model_name == 'Gaussian':
                print(f"  Line Center: {result['params'][0]:.8f} cm^-1")
                print(f"  Line Strength: {result['params'][1]:.3e}")
                print(f"  σ (Gaussian Half-width): {result['params'][2]:.6f} cm^-1")
            elif model_name == 'Lorentzian':
                print(f"  Line Center: {result['params'][0]:.8f} cm^-1")
                print(f"  Line Strength: {result['params'][1]:.3e}")
                print(f"  γ (Lorentzian Half-width): {result['params'][2]:.6f} cm^-1")
            elif model_name == 'Voigt':
                print(f"  Line Center: {result['params'][0]:.8f} cm^-1")
                print(f"  Line Strength: {result['params'][1]:.3e}")
                print(f"  γ (Lorentzian Half-width): {result['params'][2]:.6f} cm^-1")
                print(f"  σ (Gaussian Half-width): {result['params'][3]:.6f} cm^-1")
            elif model_name == 'Galatry':
                print(f"  Line Center: {result['params'][0]:.8f} cm^-1")
                print(f"  Line Strength: {result['params'][1]:.3e}")
                print(f"  γ (Lorentzian Half-width): {result['params'][2]:.6f} cm^-1")
                print(f"  σ (Gaussian Half-width): {result['params'][3]:.6f} cm^-1")
                print(f"  β (Dicke Narrowing): {result['params'][4]:.6f}")
            elif model_name == 'SD-Voigt':
                print(f"  Line Center: {result['params'][0]:.8f} cm^-1")
                print(f"  Line Strength: {result['params'][1]:.3e}")
                print(f"  γ (Lorentzian Half-width): {result['params'][2]:.6f} cm^-1")
                print(f"  σ (Gaussian Half-width): {result['params'][3]:.6f} cm^-1")
                print(f"  γ₂ (Speed-dependent Broadening): {result['params'][4]:.6f}")
                print(f"  δ₂ (Speed-dependent Shift): {result['params'][5]:.6f}")
            elif model_name == 'HT':
                print(f"  Line Center: {result['params'][0]:.8f} cm^-1")
                print(f"  Line Strength: {result['params'][1]:.3e}")
                print(f"  γ (Lorentzian Half-width): {result['params'][2]:.6f} cm^-1")
                print(f"  σ (Gaussian Half-width): {result['params'][3]:.6f} cm^-1")
                print(f"  γ₂ (Speed-dependent Broadening): {result['params'][4]:.6f}")
                print(f"  δ₂ (Speed-dependent Shift): {result['params'][5]:.6f}")
                print(f"  νVC (Dicke Narrowing): {result['params'][6]:.6f} cm^-1/atm")
                print(f"  η (Correlation Parameter): {result['params'][7]:.6f}")
    
    # Save fitting results to CSV file
    save_results_to_csv(mats_results, model_results, absorbance)
    
    # Calculate fit quality metrics
    print("\nFitting Quality Assessment:")
    print("=" * 50)
    
    # Calculate RMSE and R-squared for MATS models
    print("\nMATS Models:")
    for model_name, result in mats_results.items():
        if result is not None:
            residuals = absorbance - result['model']
            rmse = np.sqrt(np.mean(residuals**2))
            ss_total = np.sum((absorbance - np.mean(absorbance))**2)
            ss_residual = np.sum(residuals**2)
            r_squared = 1 - (ss_residual / ss_total)
            print(f"  {model_name}:")
            print(f"    RMSE: {rmse:.6e}")
            print(f"    R²: {r_squared:.6f}")
    
    # Calculate RMSE and R-squared for simple models
    print("\nSimple Models:")
    for model_name, result in model_results.items():
        if result is not None:
            residuals = absorbance - result['model']
            rmse = np.sqrt(np.mean(residuals**2))
            ss_total = np.sum((absorbance - np.mean(absorbance))**2)
            ss_residual = np.sum(residuals**2)
            r_squared = 1 - (ss_residual / ss_total)
            print(f"  {model_name}:")
            print(f"    RMSE: {rmse:.6e}")
            print(f"    R²: {r_squared:.6f}")

# Save results to CSV file
def save_results_to_csv(mats_results, model_results, absorbance):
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
                    'Model': model_name,
                    'Line Center (cm^-1)': result['params'][0],
                    'Line Strength': result['params'][1],
                    'Gaussian Half-width (cm^-1)': result['params'][2],
                    'RMSE': rmse,
                    'R-squared': r_squared
                }
            elif model_name == 'Lorentzian':
                row = {
                    'Model': model_name,
                    'Line Center (cm^-1)': result['params'][0],
                    'Line Strength': result['params'][1],
                    'Lorentzian Half-width (cm^-1)': result['params'][2],
                    'RMSE': rmse,
                    'R-squared': r_squared
                }
            elif model_name == 'Voigt':
                row = {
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
    df.to_csv('fit_results.csv', index=False)
    print("Fitting results saved to fit_results.csv")

if __name__ == "__main__":
    main() 