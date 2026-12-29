"""
Sustainability Analytics Engine & Executive Insights
Decarbonizing Business Travel Project
"""

import os
import json
import numpy as np
import pandas as pd

CONTINENT_MAP = {
    'US': 'North America', 'CA': 'North America', 'MX': 'North America',
    'DE': 'Europe', 'ES': 'Europe', 'FR': 'Europe', 'GB': 'Europe',
    'IT': 'Europe', 'NL': 'Europe', 'PT': 'Europe', 'RU': 'Europe', 'TR': 'Europe',
    'CN': 'Asia', 'JP': 'Asia', 'IN': 'Asia', 'SG': 'Asia',
    'AU': 'Oceania', 'NZ': 'Oceania',
    'BR': 'South America', 'AR': 'South America', 'ZA': 'Africa'
}

# DEFRA Official Industry Emissions Multipliers (relative to Economy Flight)
DEFRA_MULTIPLIERS = {
    'Economy Flight': 1.0,
    'Business Class Flight': 2.9,
    'First Class Flight': 4.0
}

def run_sustainability_analysis(base_dir):
    pub_dir = os.path.join(base_dir, 'ps', 'Public Dataset')
    trip = pd.read_csv(os.path.join(pub_dir, 'public_trip_data.csv'))
    log = pd.read_csv(os.path.join(pub_dir, 'public_trip_event_log.csv'))
    attr = pd.read_csv(os.path.join(pub_dir, 'public_trip_event_attributes.csv'))
    
    # ---------------------------------------------------------
    # 1. EMISSIONS PROFILE (Overall KPIs)
    # ---------------------------------------------------------
    total_emissions_kg = trip['TotalCO2e'].sum()
    total_spend_usd = trip['NetCosts'].sum()
    total_trips = len(trip)
    high_carbon_trips = int(trip['HighCarbon'].sum())
    high_carbon_pct = (high_carbon_trips / total_trips) * 100
    avg_emissions_per_trip = trip['TotalCO2e'].mean()
    avg_cost_per_trip = trip['NetCosts'].mean()
    
    # Mode breakdown
    mode_emissions = trip.groupby('ShippingTypeDescription')['TotalCO2e'].sum().reset_index()
    mode_emissions['PctTotal'] = (mode_emissions['TotalCO2e'] / total_emissions_kg) * 100
    mode_emissions['TripCount'] = trip.groupby('ShippingTypeDescription').size().values
    mode_emissions['AvgEmissions'] = trip.groupby('ShippingTypeDescription')['TotalCO2e'].mean().values
    mode_emissions = mode_emissions.sort_values('TotalCO2e', ascending=False)
    
    # Flight vs Ground
    flight_trips = trip[trip['ShippingTypeDescription'].str.contains('Flight')]
    flight_emissions_kg = flight_trips['TotalCO2e'].sum()
    flight_emissions_pct = (flight_emissions_kg / total_emissions_kg) * 100
    
    # Cabin class comparison vs DEFRA
    economy_avg = trip[trip['ShippingTypeDescription'] == 'Economy Flight']['TotalCO2e'].mean()
    business_avg = trip[trip['ShippingTypeDescription'] == 'Business Class Flight']['TotalCO2e'].mean()
    first_avg = trip[trip['ShippingTypeDescription'] == 'First Class Flight']['TotalCO2e'].mean()
    
    company_multipliers = {
        'Economy Flight': 1.0,
        'Business Class Flight': business_avg / economy_avg,
        'First Class Flight': first_avg / economy_avg
    }
    
    # ---------------------------------------------------------
    # 2. REGIONAL BENCHMARKING & HOTSPOT DISCOVERY
    # ---------------------------------------------------------
    trip['OriginContinent'] = trip['DepartureLocationCountry'].map(CONTINENT_MAP).fillna('Other')
    trip['DestContinent'] = trip['ArrivalLocationCountry'].map(CONTINENT_MAP).fillna('Other')
    trip['Route'] = trip['DepartureLocationCity'] + ' -> ' + trip['ArrivalLocationCity']
    
    regional_emissions = trip.groupby('OriginContinent').agg(
        TotalCO2e=('TotalCO2e', 'sum'),
        NetCosts=('NetCosts', 'sum'),
        TripCount=('TripID', 'count'),
        HighCarbonCount=('HighCarbon', 'sum')
    ).reset_index()
    regional_emissions['CO2ePct'] = (regional_emissions['TotalCO2e'] / total_emissions_kg) * 100
    regional_emissions['HighCarbonPct'] = (regional_emissions['HighCarbonCount'] / regional_emissions['TripCount']) * 100
    regional_emissions = regional_emissions.sort_values('TotalCO2e', ascending=False)
    
    country_emissions = trip.groupby('DepartureLocationCountry').agg(
        TotalCO2e=('TotalCO2e', 'sum'),
        NetCosts=('NetCosts', 'sum'),
        TripCount=('TripID', 'count')
    ).reset_index()
    country_emissions['CO2ePct'] = (country_emissions['TotalCO2e'] / total_emissions_kg) * 100
    country_emissions = country_emissions.sort_values('TotalCO2e', ascending=False)
    
    # Business Unit breakdown
    bu_emissions = trip.groupby('BusinessUnit').agg(
        TotalCO2e=('TotalCO2e', 'sum'),
        NetCosts=('NetCosts', 'sum'),
        TripCount=('TripID', 'count'),
        HighCarbonRate=('HighCarbon', 'mean')
    ).reset_index()
    bu_emissions['CO2ePct'] = (bu_emissions['TotalCO2e'] / total_emissions_kg) * 100
    bu_emissions = bu_emissions.sort_values('TotalCO2e', ascending=False)
    
    # Travel Purpose breakdown
    purpose_emissions = trip.groupby('Purpose').agg(
        TotalCO2e=('TotalCO2e', 'sum'),
        NetCosts=('NetCosts', 'sum'),
        TripCount=('TripID', 'count'),
        HighCarbonRate=('HighCarbon', 'mean')
    ).reset_index()
    purpose_emissions['CO2ePct'] = (purpose_emissions['TotalCO2e'] / total_emissions_kg) * 100
    purpose_emissions = purpose_emissions.sort_values('TotalCO2e', ascending=False)
    
    # ---------------------------------------------------------
    # 3. POLICY COMPLIANCE IMPACT
    # ---------------------------------------------------------
    policy_summary = trip.groupby('OutOfPolicy').agg(
        TripCount=('TripID', 'count'),
        TotalCO2e=('TotalCO2e', 'sum'),
        AvgCO2e=('TotalCO2e', 'mean'),
        TotalCost=('NetCosts', 'sum'),
        AvgCost=('NetCosts', 'mean'),
        HighCarbonRate=('HighCarbon', 'mean')
    ).reset_index()
    
    out_avg = policy_summary[policy_summary['OutOfPolicy'] == 'Yes']['AvgCO2e'].values[0]
    in_avg = policy_summary[policy_summary['OutOfPolicy'] == 'No']['AvgCO2e'].values[0]
    out_of_policy_penalty_pct = ((out_avg - in_avg) / in_avg) * 100
    
    # ---------------------------------------------------------
    # 4. PROCESS BOTTLENECKS & CONFORMANCE
    # ---------------------------------------------------------
    log_dt = log.copy()
    ts_str = log_dt['EventTimestamp'].astype(str).str.replace('-', '/')
    ts_str = ts_str.mask(ts_str.str.len() == 16, ts_str + ':00')
    log_dt['EventTimestamp'] = pd.to_datetime(ts_str, format='%m/%d/%Y %H:%M:%S')
    log_dt = log_dt.sort_values(['TripID', 'StepOrder'])
    
    # Milestone delays
    book_ts = log_dt[log_dt['EventName'] == 'Book Mode of Transportation'].groupby('TripID')['EventTimestamp'].first()
    sub_ts = log_dt[log_dt['EventName'] == 'Submit Travel Request'].groupby('TripID')['EventTimestamp'].first()
    app_ts = log_dt[log_dt['EventName'] == 'Travel Request Approved'].groupby('TripID')['EventTimestamp'].first()
    
    book_to_sub_hours = (sub_ts - book_ts).dt.total_seconds() / 3600.0
    sub_to_app_hours = (app_ts - sub_ts).dt.total_seconds() / 3600.0
    
    # Conformance
    is_same = (log_dt['TripID'] == log_dt['TripID'].shift(1))
    is_back = (log_dt['EventTimestamp'] < log_dt['EventTimestamp'].shift(1))
    trips_ooo = log_dt[is_same & is_back]['TripID'].nunique()
    variant_counts = attr['ProcessCode'].nunique()
    std_variant_pct = (attr['ProcessCode'] == 'V1').mean() * 100
    
    # ---------------------------------------------------------
    # 5. TRAIN-SWAP MODAL SUBSTITUTION ANALYSIS
    # ---------------------------------------------------------
    trip['is_flight'] = trip['ShippingTypeDescription'].str.contains('Flight')
    trip['is_train'] = trip['ShippingTypeDescription'] == 'Train'
    
    routes = trip[['DepartureLocationCity', 'ArrivalLocationCity']].drop_duplicates()
    train_swap_results = []
    
    for _, row in routes.iterrows():
        dep_city = row['DepartureLocationCity']
        arr_city = row['ArrivalLocationCity']
        
        on_route = trip[(trip['DepartureLocationCity'] == dep_city) & (trip['ArrivalLocationCity'] == arr_city)]
        flights_on_route = on_route[on_route['is_flight']]
        trains_on_route = on_route[on_route['is_train']]
        
        if len(flights_on_route) >= 50 and len(trains_on_route) >= 50:
            avg_flight_co2 = flights_on_route['TotalCO2e'].mean()
            avg_train_co2 = trains_on_route['TotalCO2e'].mean()
            co2_saved_per_trip = avg_flight_co2 - avg_train_co2
            
            avg_flight_cost = flights_on_route['NetCosts'].mean()
            avg_train_cost = trains_on_route['NetCosts'].mean()
            cost_saved_per_trip = avg_flight_cost - avg_train_cost
            
            num_flights = len(flights_on_route)
            total_co2_saved = co2_saved_per_trip * num_flights
            total_cost_saved = cost_saved_per_trip * num_flights
            
            dep_country = on_route['DepartureLocationCountry'].iloc[0]
            arr_country = on_route['ArrivalLocationCountry'].iloc[0]
            dep_cont = CONTINENT_MAP.get(dep_country, 'Other')
            arr_cont = CONTINENT_MAP.get(arr_country, 'Other')
            is_same_cont = (dep_cont == arr_cont)
            
            train_swap_results.append({
                'Route': f'{dep_city} -> {arr_city}',
                'DepartureCity': dep_city,
                'ArrivalCity': arr_city,
                'DepartureCountry': dep_country,
                'ArrivalCountry': arr_country,
                'SameContinent': is_same_cont,
                'FlightCount': num_flights,
                'TrainCount': len(trains_on_route),
                'AvgFlightCO2': avg_flight_co2,
                'AvgTrainCO2': avg_train_co2,
                'CO2SavedPerTrip': co2_saved_per_trip,
                'TotalCO2SavedKg': total_co2_saved,
                'AvgFlightCost': avg_flight_cost,
                'AvgTrainCost': avg_train_cost,
                'CostSavedPerTrip': cost_saved_per_trip,
                'TotalCostSavedUSD': total_cost_saved,
                'CheaperAndCleaner': (cost_saved_per_trip > 0)
            })
            
    df_train_swap = pd.DataFrame(train_swap_results).sort_values('TotalCO2SavedKg', ascending=False)
    
    total_swap_co2_saved = df_train_swap['TotalCO2SavedKg'].sum()
    total_swap_cost_saved = df_train_swap['TotalCostSavedUSD'].sum()
    swap_co2_pct_reduction = (total_swap_co2_saved / total_emissions_kg) * 100
    win_win_routes_count = df_train_swap['CheaperAndCleaner'].sum()
    
    # ---------------------------------------------------------
    # 6. SANITY / REALITY LAYER EVALUATION
    # ---------------------------------------------------------
    # Evaluate how much data is impacted if physical feasibility is applied:
    intercontinental_ground = trip[(~trip['ShippingTypeDescription'].str.contains('Flight')) & 
                                   (trip['OriginContinent'] != trip['DestContinent'])]
    intercontinental_ground_count = len(intercontinental_ground)
    intercontinental_ground_pct = (intercontinental_ground_count / total_trips) * 100
    
    # Realistic rail routes: within same continent
    realistic_rail_routes = df_train_swap[df_train_swap['SameContinent']]
    realistic_co2_saved = realistic_rail_routes['TotalCO2SavedKg'].sum()
    realistic_cost_saved = realistic_rail_routes['TotalCostSavedUSD'].sum()
    
    # ---------------------------------------------------------
    # 7. NET ZERO 2030 GLIDEPATH
    # ---------------------------------------------------------
    # 2024 annual baseline (derived directly from dataset total — no stale hardcoded constant)
    baseline_2024_co2 = float(total_emissions_kg)
    annual_reduction_pct_required = 100.0 / 6.0 # 16.7% per year to reach 0 by 2030
    
    years = [2024, 2025, 2026, 2027, 2028, 2029, 2030]
    glidepath = [baseline_2024_co2 * (1.0 - (y - 2024) / 6.0) for y in years]
    glidepath_table = pd.DataFrame({
        'Year': years,
        'TargetEmissions_kgCO2e': glidepath,
        'TargetEmissions_tonnes': [v / 1000.0 for v in glidepath]
    })
    
    analytics_results = {
        'total_emissions_kg': total_emissions_kg,
        'total_spend_usd': total_spend_usd,
        'total_trips': total_trips,
        'high_carbon_trips': high_carbon_trips,
        'high_carbon_pct': high_carbon_pct,
        'avg_emissions_per_trip': avg_emissions_per_trip,
        'avg_cost_per_trip': avg_cost_per_trip,
        'flight_emissions_kg': flight_emissions_kg,
        'flight_emissions_pct': flight_emissions_pct,
        'company_multipliers': company_multipliers,
        'defra_multipliers': DEFRA_MULTIPLIERS,
        'out_of_policy_penalty_pct': out_of_policy_penalty_pct,
        'book_to_sub_mean_hours': book_to_sub_hours.mean(),
        'book_to_sub_median_hours': book_to_sub_hours.median(),
        'sub_to_app_mean_hours': sub_to_app_hours.mean(),
        'sub_to_app_median_hours': sub_to_app_hours.median(),
        'trips_ooo': trips_ooo,
        'trips_ooo_pct': (trips_ooo / total_trips) * 100,
        'variant_counts': variant_counts,
        'std_variant_pct': std_variant_pct,
        'total_swap_co2_saved': total_swap_co2_saved,
        'total_swap_cost_saved': total_swap_cost_saved,
        'swap_co2_pct_reduction': swap_co2_pct_reduction,
        'win_win_routes_count': int(win_win_routes_count),
        'intercontinental_ground_count': intercontinental_ground_count,
        'intercontinental_ground_pct': intercontinental_ground_pct,
        'realistic_co2_saved': realistic_co2_saved,
        'realistic_cost_saved': realistic_cost_saved,
        'baseline_2024_co2': baseline_2024_co2,
        'annual_reduction_pct_required': annual_reduction_pct_required,
        'mode_emissions': mode_emissions.to_dict(orient='records'),
        'regional_emissions': regional_emissions.to_dict(orient='records'),
        'bu_emissions': bu_emissions.to_dict(orient='records'),
        'purpose_emissions': purpose_emissions.to_dict(orient='records'),
        'policy_summary': policy_summary.to_dict(orient='records'),
        'train_swap_routes': df_train_swap.to_dict(orient='records'),
        'glidepath': glidepath_table.to_dict(orient='records')
    }
    
    return analytics_results

if __name__ == '__main__':
    base_dir = r'C:\Users\sara_\.gemini\antigravity\scratch\decarbonizing_travel'
    res = run_sustainability_analysis(base_dir)
    print("=== SUSTAINABILITY ANALYTICS SUMMARY ===")
    print(f"Total Emissions: {res['total_emissions_kg']:,.0f} kg CO2e")
    print(f"Total Spend: ${res['total_spend_usd']:,.0f}")
    print(f"Total Trips: {res['total_trips']:,} ({res['high_carbon_pct']:.1f}% High Carbon)")
    print(f"Flight Emissions: {res['flight_emissions_pct']:.1f}% of total")
    print(f"Out of Policy Emissions Penalty: +{res['out_of_policy_penalty_pct']:.1f}%")
    print(f"Booking to Submit Delay: Mean {res['book_to_sub_mean_hours']:.1f}h (Median {res['book_to_sub_median_hours']:.1f}h)")
    print(f"Process Variant Consistency: Standard path V1 = {res['std_variant_pct']:.1f}% across {res['variant_counts']} variants")
    print(f"Train Swap (Precedent): {len(res['train_swap_routes'])} routes, saves {res['total_swap_co2_saved']:,.0f} kg CO2e (-{res['swap_co2_pct_reduction']:.1f}%) & saves ${res['total_swap_cost_saved']:,.0f}")
    print(f"Sanity Layer: {res['intercontinental_ground_pct']:.2f}% of trips are cross-ocean ground trips. Realistic continental rail saves {res['realistic_co2_saved']:,.0f} kg CO2e.")
