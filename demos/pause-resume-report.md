# DATA FACTORY report - python-programming

- **Topic:** Python programming
- **Type:** programming
- **Created:** 2026-12-21T07:03:58Z
- **Target size:** 5 MB (5.00 MB)
- **Target reached:** NO

## Size accounting (measured on disk)

| stage | bytes | human |
|---|---:|---|
| raw | 2192309 | 2.19 MB |
| extracted | 1914026 | 1.91 MB |
| cleaned | 1557863 | 1.56 MB |
| verified | 1566127 | 1.57 MB |
| exported | 1473049 | 1.47 MB |

## Records

- raw: 331
- extracted: 314
- cleaned: 232
- exported: 232
- rejected during cleaning: 15
- verification: VERIFIED=192, UNCERTAIN=40, INVALID=0
- corroborated across sources: 0

## Sources

- providers: {'pypi': 232}
- distinct providers used: 1

## Licenses

- Apache-2.0: 18
- MIT License: 35
- unknown: 40
- MIT: 80
- GNU General Public License v3 (GPLv3): 4
- GPLv2: 1
- Proprietary: 1
- MIT OR Apache-2.0: 3
- Apache 2.0: 1
- BSD: 1
- Apache License 2.0: 1
- MIT License
        
        Copyright (c) 2026 Nicollas Rezende
        
        Permission is hereby granted, free of charge, to any person obtaining a copy
        of this software and associated d: 1
- BSD-3-Clause: 4
- BSD-3: 1
- GNU GENERAL PUBLIC LICENSE
                               Version 3, 29 June 2007
        
         Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>
         Everyone is permitted: 1

## Provider results

- **pypi**: ok:331

## Counters

```json
{
  "discovered": 6,
  "raw_bytes": 28134,
  "payloads": 6,
  "extracted_records": 5,
  "extract_empty": 1,
  "cleaned_records": 62,
  "cleaned_bytes": 323905,
  "clean_kept": 62,
  "clean_reject:too_short": 7,
  "clean_reject:too_few_words": 13,
  "clean_rejected": 15,
  "clean_reject:off_topic": 6,
  "skipped_resume": 40,
  "clean_reject:malformed_tokens": 2,
  "clean_reject:link_stuffed": 1,
  "clean_reject:duplicate_near": 1,
  "clean_reject:repeated_lines": 1,
  "verified_records": 232
}
```

## Why the target was not reached

The system reports actual measured output and never pads with duplicates or filler text. Common causes: reachable permitted sources exhausted for the topic, rate limits, network restrictions in the environment, or resource budgets (max raw bytes / max records) reached first.

## Files

- `workdir-pause/export/python-programming/data-00000.jsonl` - 232 records, 1.47 MB

### SHA-256 checksums

```
d58acbdb8c9c92d72cf861b5d752cf6ac21b6b7b07ba51aaeafea0c0f18357b8  data-00000.jsonl
```
