#!/usr/bin/env python3
"""
Totoloto Web Scraper
Extracts draw results from winningnumbers.eu totoloto page
Players choose 5 numbers from 1-49 and 1 Lucky Number from 1-13
Draws occur on Wednesdays and Saturdays
"""

import re
import requests
from urllib.parse import urljoin
from datetime import datetime
import csv
import time
from bs4 import BeautifulSoup

class TotolotoWebScraper:
    def __init__(self):
        self.base_url = "https://winningnumbers.eu/portugal/totoloto/"
        self.results = []
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def parse_date(self, date_string):
        """Parse date from various formats"""
        try:
            # Try different date formats
            for fmt in ['%d/%m/%Y', '%d-%m-%Y', '%Y-%m-%d']:
                try:
                    if ' - ' in date_string:
                        date_part = date_string.split(' - ')[-1].strip()
                    else:
                        date_part = date_string.strip()
                    return datetime.strptime(date_part, fmt)
                except ValueError:
                    continue
            return None
        except Exception:
            return None
    
    def scrape_month_data(self, year, month):
        """Scrape data for a specific month and year"""
        print(f"Scraping {year}-{month:02d}...")
        
        try:
            # Get the main page first to get the form
            response = self.session.get(self.base_url)
            if response.status_code != 200:
                print(f"Failed to access main page: {response.status_code}")
                return []
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find the form
            form = soup.find('form')
            if not form:
                print("No form found on page")
                return []
            
            # Prepare form data
            form_data = {
                'month': str(month),
                'year': str(year)
            }
            
            # Submit the form
            form_action = form.get('action', '')
            if form_action:
                submit_url = urljoin(self.base_url, form_action)
            else:
                submit_url = self.base_url
            
            response = self.session.post(submit_url, data=form_data)
            if response.status_code != 200:
                print(f"Failed to submit form: {response.status_code}")
                return []
            
            # Parse the results
            soup = BeautifulSoup(response.content, 'html.parser')
            results = []
            
            # Look for results in the specific winningnumbers.eu format
            # Find all h2 headers with dates and their corresponding result tables
            h2_headers = soup.find_all('h2')
            
            for h2 in h2_headers:
                try:
                    header_text = h2.get_text().strip()
                    
                    # Extract date from header like "Totoloto 27 agosto 2025   (27/08/2025) 69/2025"
                    date_match = re.search(r'\((\d{2}/\d{2}/\d{4})\)', header_text)
                    if not date_match:
                        continue
                    
                    date_str = date_match.group(1)
                    draw_date = self.parse_date(date_str)
                    
                    if not draw_date:
                        continue
                    
                    # Find the next table with class "results2"
                    next_table = h2.find_next('table', class_='results2')
                    if not next_table:
                        continue
                    
                    # Extract numbers from nested TD structure
                    # Structure: <td>7<td>10<td>14<td>24<td>35<td class="xy"><td>9</td></td></td></td></td></td></td>
                    
                    # Simple approach: use regex to find all individual numbers in the HTML
                    table_html = str(next_table)
                    
                    # Find all text content that appears directly inside <td> tags
                    # Pattern: <td...>NUMBER<td or </td>
                    number_pattern = r'<td[^>]*>(\d+)(?=<td|</td>)'
                    matches = re.findall(number_pattern, table_html)
                    
                    numbers = [int(match) for match in matches if match.isdigit()]
                    
                    # Filter to get only valid totoloto numbers
                    valid_main = [n for n in numbers if 1 <= n <= 49]
                    valid_lucky = [n for n in numbers if 1 <= n <= 13]
                    
                    if len(valid_main) >= 5 and len(valid_lucky) >= 1:
                        main_numbers = sorted(valid_main[:5])
                        lucky_number = valid_lucky[-1]  # Take the last valid lucky number
                        
                        # Validate totoloto constraints
                        if (all(1 <= n <= 49 for n in main_numbers) and 
                            1 <= lucky_number <= 13 and
                            len(set(main_numbers)) == 5):
                            
                            results.append({
                                'date': draw_date,
                                'main_numbers': main_numbers,
                                'lucky_number': lucky_number
                            })
                            print(f"✓ {draw_date.strftime('%d/%m/%Y')}: {main_numbers} + Lucky: {lucky_number}")
                
                except Exception as e:
                    print(f"Error parsing draw: {e}")
                    continue
            
            time.sleep(1)  # Be respectful to the server
            return results
            
        except Exception as e:
            print(f"Error scraping {year}-{month:02d}: {e}")
            return []
    
    def extract_draw_data(self, start_year=2020, end_year=2024):
        """Extract draw data from multiple years"""
        print(f"Scraping Totoloto data from {start_year} to {end_year}...")
        
        all_results = []
        
        for year in range(start_year, end_year + 1):
            for month in range(1, 13):
                month_results = self.scrape_month_data(year, month)
                all_results.extend(month_results)
        
        # Remove duplicates and sort by date
        seen = set()
        unique_results = []
        for result in all_results:
            key = (result['date'].strftime('%Y-%m-%d'), tuple(result['main_numbers']), result['lucky_number'])
            if key not in seen:
                seen.add(key)
                unique_results.append(result)
        
        self.results = sorted(unique_results, key=lambda x: x['date'])
        print(f"\nTotal unique draws: {len(self.results)}")
        return self.results
    
    def save_to_csv(self, output_file='data/scraped_totoloto_results.csv'):
        """Save results to CSV in chronological order"""
        if not self.results:
            print("No results to save")
            return
        
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['Date', 'Main1', 'Main2', 'Main3', 'Main4', 'Main5', 'Lucky']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for result in self.results:
                writer.writerow({
                    'Date': result['date'].strftime('%Y-%m-%d'),
                    'Main1': result['main_numbers'][0],
                    'Main2': result['main_numbers'][1],
                    'Main3': result['main_numbers'][2],
                    'Main4': result['main_numbers'][3],
                    'Main5': result['main_numbers'][4],
                    'Lucky': result['lucky_number']
                })
        
        print(f"Results saved to {output_file}")
    
    def show_summary(self):
        """Display extraction summary"""
        if not self.results:
            print("No results extracted")
            return
        
        print(f"\n=== TOTOLOTO EXTRACTION SUMMARY ===")
        print(f"Total draws: {len(self.results)}")
        print(f"Date range: {self.results[0]['date'].strftime('%d/%m/%Y')} to {self.results[-1]['date'].strftime('%d/%m/%Y')}")
        
        print(f"\nFirst 5 draws (chronological order):")
        for i in range(min(5, len(self.results))):
            result = self.results[i]
            main = result['main_numbers']
            lucky = result['lucky_number']
            print(f"{i+1:2d}. {result['date'].strftime('%d/%m/%Y')}: {main[0]:02d}-{main[1]:02d}-{main[2]:02d}-{main[3]:02d}-{main[4]:02d} + Lucky: {lucky:02d}")
        
        print(f"\nLast 5 draws:")
        start_idx = max(0, len(self.results) - 5)
        for i in range(start_idx, len(self.results)):
            result = self.results[i]
            main = result['main_numbers']
            lucky = result['lucky_number']
            print(f"{i+1:2d}. {result['date'].strftime('%d/%m/%Y')}: {main[0]:02d}-{main[1]:02d}-{main[2]:02d}-{main[3]:02d}-{main[4]:02d} + Lucky: {lucky:02d}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Totoloto Web Scraper')
    parser.add_argument('--start-year', type=int, default=2020, help='Start year (default: 2020)')
    parser.add_argument('--end-year', type=int, default=2024, help='End year (default: 2024)')
    
    args = parser.parse_args()
    
    print("Totoloto Web Scraper")
    print("=" * 25)
    print("Scraping from winningnumbers.eu")
    
    scraper = TotolotoWebScraper()
    
    try:
        # Extract data
        results = scraper.extract_draw_data(args.start_year, args.end_year)
        
        if results:
            # Show summary
            scraper.show_summary()
            
            # Save to CSV
            scraper.save_to_csv()
            print(f"\n✅ Scraping completed successfully!")
            print(f"Data saved to data/scraped_totoloto_results.csv")
            return 0
        else:
            print("❌ No valid draws found")
            print("The website structure might have changed or be protected.")
            return 1
            
    except Exception as e:
        print(f"❌ Error during scraping: {e}")
        return 1

if __name__ == "__main__":
    exit(main())