# DATA FACTORY report - python-educational

- **Topic:** Python programming containing beginner-to-advanced programming knowledge, source code, tutorials, questions, answers and examples
- **Type:** educational
- **Created:** 2026-12-21T07:43:31Z
- **Target size:** 100 MB (100.00 MB)
- **Target reached:** yes

## Size accounting (measured on disk)

| stage | bytes | human |
|---|---:|---|
| raw | 198031999 | 198.03 MB |
| extracted | 165780544 | 165.78 MB |
| cleaned | 105167553 | 105.17 MB |
| verified | 105446221 | 105.45 MB |
| exported | 136506164 | 136.51 MB |

## Records

- raw: 10230
- extracted: 9455
- cleaned: 7706
- exported: 7706
- rejected during cleaning: 1749
- verification: VERIFIED=6811, UNCERTAIN=895, INVALID=0
- corroborated across sources: 337

## Sources

- providers: {'pypi': 4221, 'npm': 2399, 'github': 1086}
- distinct providers used: 3

## Licenses

- APACHE-2.0: 2
- Apache-2.0: 798
- MIT: 3147
- MIT License: 396
- BSD-2-Clause: 27
- LicenseRef-Proprietary: 3
- unknown: 875
- MIT AND OFL-1.1: 1
- OFL-1.1: 4
- Proprietary: 8
- Unlicense: 25
- GPL-3.0-or-later: 38
- Apache 2.0: 33
- CC-BY-NC-4.0: 3
- MIT License
        
        Copyright (c) 2026 Nicollas Rezende
        
        Permission is hereby granted, free of charge, to any person obtaining a copy
        of this software and associated d: 1

## Provider results

- **pypi**: cancelled
- **github**: cancelled
- **npm**: cancelled

## Counters

```json
{
  "discovered": 14352,
  "raw_bytes": 185642955,
  "payloads": 10230,
  "extracted_records": 9455,
  "extract_empty": 775,
  "cleaned_records": 7706,
  "cleaned_bytes": 93462198,
  "clean_kept": 7706,
  "clean_reject:too_short": 325,
  "clean_reject:too_few_words": 678,
  "clean_rejected": 1749,
  "clean_reject:link_stuffed": 219,
  "clean_reject:malformed_tokens": 18,
  "clean_reject:duplicate_near": 656,
  "clean_reject:off_topic": 162,
  "clean_reject:repeated_lines": 27,
  "clean_reject:nonsensical_binary_like": 8,
  "clean_reject:duplicate_exact": 76,
  "skipped_resume": 4098,
  "clean_reject:too_long": 150,
  "clean_reject:spam_content": 7,
  "clean_reject:empty_text": 1,
  "verified_records": 7706
}
```

## Files

- `workdir-demo/export/python-educational/data-00000.jsonl` - 7706 records, 102.30 MB
- `workdir-demo/export/python-educational/data-00000.parquet` - 7706 records, 34.21 MB

### SHA-256 checksums

```
764616a0f408af654728e3e2cca5ce345b1beb8f60130e6280cd606bebd884a5  data-00000.jsonl
ad775fd6da5f0e51369d310c264be2c3c88f6f21947d97e596fe44c79bcc013c  data-00000.parquet
```
