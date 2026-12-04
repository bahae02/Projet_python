Inside Airbnb – Barcelona



Understanding the Airbnb Rental Market in Barcelona: An Exploratory Analysis of Pricing, Geographical Distribution, Accommodation Types, and Guest Review Activity.



This project aims to investigate the structure and characteristics of the Airbnb market in Barcelona by examining the geographical distribution of listings, price variations across neighbourhoods, accommodation types, and guest review activity. The objective is to identify the main patterns and differences within the city's short-term rental market.



In this project we will answer these questions :

&#x09;-How do the distribution and prices of Airbnb accommodation types vary across 	Barcelona’s districts?

&#x09;-Do hosts managing multiple listings charge different prices from single-	listing hosts?

&#x09;-Is there a relationship between listing prices and recent review activity?
1. Overview
This stage of the Python for Data Science project assesses data quality and prepares reliable datasets for exploratory analysis. The raw data is preserved. src/inspection.py identifies quality issues, while src/cleaning.py applies justified corrections and validates the resulting datasets.
2. Initial inspection
Statistics were computed from the supplied listings (1).csv, reviews.csv and neighbourhoods (1).csv using the existing modules.
| Indicator | Listings | Reviews | Neighbourhoods |
|---|---:|---:|---:|
| Rows | 15,236 | 1,127,248 | 73 |
| Columns | 19 | 2 | 2 |
| Duplicate occurrences | 0 | 49,797 | 0 |
| Missing cells | 16,739 | 0 | 0 |
| Rows with missing values | 8,190 | 0 | 0 |
Missing values by column
| Column | Before | Missing % before | After | Missing % after |
|---|---:|---:|---:|---:|
| `license` | 5,466 | 35.88% | 5,466 | 35.88% |
| `last_review` | 3,301 | 21.67% | 3,301 | 21.67% |
| `reviews_per_month` | 3,301 | 21.67% | 0 | 0.00% |
| `price` | 2,626 | 17.24% | 2,626 | 17.24% |
| `minimum_nights` | 2,045 | 13.42% | 2,045 | 13.42% |
| **Total missing cells** | **16,739** | **5.78%** | **13,438** | **4.64%** |
Column percentages use the number of listing rows as denominator; total percentages use all 289,484 listing cells. 8,190 listings (53.75%) contain at least one missing value both before and after cleaning. Reviews and neighbourhoods contain no missing cells.
Duplicate analysis
duplicated() counts repeated occurrences after the first. duplicated(keep=False) identifies all rows involved, including first occurrences. Reviews contain 49,797 repeated occurrences (4.42%) and 87,378 involved rows (7.75%). Neither listings nor neighbourhoods contains identical rows. Summary reviews contain only a listing identifier and a date, so distinct reviews may have identical values. All review rows are retained.
| Issue | Treatment | Justification |
|---|---|---|
| Missing prices | Preserve; exclude only from price analysis | Avoid invented prices |
| Missing minimum nights | Preserve | Unknown booking conditions |
| Missing licence | Preserve | Unknown does not establish licensing status |
| Missing last review | Preserve as NaT; convert dates | No known review date |
| Missing reviews per month | Fill with zero only when total reviews is zero | No observed review activity |
| Listing duplicates | Remove exact duplicates; reject missing/conflicting IDs | Prevent double counting |
| Review duplicates | Preserve | Listing/date pairs do not uniquely identify reviews |
| Invalid review dates or missing review keys | Exclude unusable rows | Cannot support reliable review analysis |
| Nonpositive price or minimum nights | Convert to missing | Invalid for these variables |
| Availability outside 0–365 | Convert to missing | Invalid annual availability |
| Extreme positive prices | Preserve | Outliers are not necessarily errors |
| Neighbourhood keys | Strip whitespace, exclude missing keys, remove repeated keys | Consistent reference table |


