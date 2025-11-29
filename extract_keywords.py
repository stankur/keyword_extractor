import json
from keybert import KeyBERT
from collections import defaultdict
from datetime import datetime
import re

def parse_date(date_str):
    """Parse various date formats and extract year."""
    if not date_str:
        return None
    
    # Try to extract year from common formats
    year_match = re.search(r'\b(20\d{2})\b', date_str)
    if year_match:
        return int(year_match.group(1))
    return None

def build_company_groups(data):
    """Group companies that share articles (union-find)."""
    title_to_companies = defaultdict(set)
    
    for entry in data:
        title = entry.get('title', '')
        company = entry.get('company', '')
        if title and company:
            title_to_companies[title].add(company)
    
    # Build company groups
    company_to_group = {}
    group_id_counter = 0
    
    for title, companies in title_to_companies.items():
        companies_list = list(companies)
        
        # Find existing groups
        existing_groups = {company_to_group.get(c) for c in companies_list if c in company_to_group}
        existing_groups.discard(None)
        
        if existing_groups:
            # Merge into smallest group_id
            target_group = min(existing_groups)
            # Reassign all other groups to target
            for company in company_to_group:
                if company_to_group[company] in existing_groups:
                    company_to_group[company] = target_group
        else:
            # Create new group
            target_group = group_id_counter
            group_id_counter += 1
        
        # Assign all companies in this title to the group
        for company in companies_list:
            company_to_group[company] = target_group
    
    return company_to_group

def main():
    print("Loading data...")
    with open('filtered.json', 'r') as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} entries")
    
    # Build company groups
    print("Building company groups...")
    company_groups = build_company_groups(data)
    print(f"Found {len(set(company_groups.values()))} unique company groups from {len(company_groups)} companies")
    
    print("Initializing KeyBERT model...")
    
    # Use a lightweight model that works well on CPU
    kw_model = KeyBERT(model='all-MiniLM-L6-v2')
    
    # Extract keywords for each title
    print("Extracting keywords...")
    results = []
    seen_titles = set()
    
    # Track keywords per company group (for deduplication)
    keywords_per_group = defaultdict(set)
    keywords_per_group_per_year = defaultdict(lambda: defaultdict(set))
    
    # Final aggregated counts
    all_keywords = defaultdict(int)
    keywords_by_year = defaultdict(lambda: defaultdict(int))
    
    for idx, entry in enumerate(data):
        if idx % 100 == 0:
            print(f"Processing {idx}/{len(data)}...")
        
        title = entry.get('title', '')
        company = entry.get('company', '')
        
        if not title:
            continue
        
        # Deduplicate titles
        if title in seen_titles:
            continue
        seen_titles.add(title)
        
        # Get company group (or use company name if no group)
        group_id = company_groups.get(company, f"solo_{company}")
        
        # Extract top 3 keywords, max 2 words
        keywords = kw_model.extract_keywords(
            title,
            keyphrase_ngram_range=(1, 2),  # Max 2 words
            stop_words='english',
            top_n=3,
            use_mmr=False  # No diversity needed
        )
        
        # Format keywords with scores
        keyword_list = [
            {"keyword": kw, "score": round(score, 4)}
            for kw, score in keywords
        ]
        
        # Build result entry
        result_entry = {
            "title": title,
            "company": company,
            "date": entry.get('date'),
            "keywords": keyword_list
        }
        results.append(result_entry)
        
        # Aggregate for summary (with deduplication per company group)
        year = parse_date(entry.get('date'))
        
        for kw, score in keywords:
            # Count keyword once per company group
            if kw not in keywords_per_group[group_id]:
                all_keywords[kw] += 1
                keywords_per_group[group_id].add(kw)
            
            # Count keyword once per company group per year
            if year:
                if kw not in keywords_per_group_per_year[year][group_id]:
                    keywords_by_year[year][kw] += 1
                    keywords_per_group_per_year[year][group_id].add(kw)
    
    # Save per-document results
    print("Saving keywords_extracted.json...")
    with open('keywords_extracted.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save aggregated summary
    print("Saving keyword_summary.json...")
    summary = {
        "total_documents": len(data),
        "all_keywords": dict(sorted(all_keywords.items(), key=lambda x: x[1], reverse=True)[:100]),  # Top 100
        "by_year": {
            year: dict(sorted(keywords.items(), key=lambda x: x[1], reverse=True)[:50])  # Top 50 per year
            for year, keywords in sorted(keywords_by_year.items())
        }
    }
    
    with open('keyword_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n✓ Done!")
    print(f"  - keywords_extracted.json: {len(results)} entries")
    print(f"  - keyword_summary.json: {len(all_keywords)} unique keywords, {len(keywords_by_year)} years")
    print(f"\nTop 10 keywords overall:")
    for kw, count in list(sorted(all_keywords.items(), key=lambda x: x[1], reverse=True))[:10]:
        print(f"  {kw}: {count}")

if __name__ == "__main__":
    main()

