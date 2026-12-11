# XM-World Batch Evaluation Report

| Model | Mode | Valid / Total | Avg Gen Time (s) | Avg New Tokens | Avg Total Tokens | Avg Code Lines | Avg Meshes | Avg Triangles | Avg Semantic Classes | Avg Semantic Cov. | Avg Render FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-haiku-5-5` | `oneshot` | **3/3** | 290.1s | 92,155 | 92,155 | 1095 | 622 | 107,663 | 15.3 | 100.0% | 4.6 |
| `claude-haiku-5-5` | `stirrup_fast` | **3/3** | 459.0s | 614,159 | 614,159 | 1116 | 877 | 110,749 | 15.7 | 100.0% | 5.8 |
| `claude-opus-5-5` | `oneshot` | **3/3** | 508.3s | 162,905 | 162,905 | 1088 | 1271 | 77,168 | 14.3 | 100.0% | 4.3 |
| `claude-opus-5-5` | `stirrup_fast` | **3/3** | 779.7s | 633,680 | 633,680 | 1096 | 1272 | 77,740 | 14.3 | 100.0% | 5.2 |
| `claude-sonnet-5-5` | `oneshot` | **1/3** | 362.2s | 71,776 | 71,776 | 1088 | 1186 | 30,590 | 15.0 | 100.0% | 3.4 |
| `claude-sonnet-5-5` | `stirrup_fast` | **3/3** | 521.0s | 724,708 | 724,708 | 1590 | 547 | 80,969 | 15.3 | 100.0% | 4.5 |
| `deepseek-v4-pro` | `oneshot` | **0/3** | 1630.4s | 97,285 | 130,906 | 1181 | 0 | 0 | 0.0 | 0.0% | 0.0 |
| `deepseek-v4-pro` | `stirrup_fast` | **1/3** | 2073.0s | 143,285 | 576,352 | 1181 | 529 | 61,412 | 12.0 | 100.0% | 6.5 |
| `deepseek-v4.1-flash` | `oneshot` | **3/3** | 227.5s | 109,928 | 258,280 | 938 | 451 | 44,948 | 13.0 | 99.8% | 7.6 |
| `deepseek-v4.1-flash` | `stirrup_fast` | **3/3** | 301.8s | 159,601 | 565,019 | 940 | 451 | 44,948 | 13.0 | 99.8% | 7.4 |
| `gemini-4-argon` | `oneshot` | **3/3** | 275.1s | 28,442 | 31,714 | 1542 | 854 | 40,284 | 12.0 | 100.0% | 7.5 |
| `gemini-4-argon` | `stirrup_fast` | **3/3** | 354.6s | 72,525 | 197,694 | 1544 | 854 | 40,844 | 12.0 | 100.0% | 6.3 |
| `gemini-4-carbon-high` | `oneshot` | **2/3** | 722.7s | 110,741 | 131,403 | 2302 | 1572 | 108,844 | 22.0 | 100.0% | 4.5 |
| `gemini-4-carbon-high` | `stirrup_fast` | **3/3** | 1130.0s | 275,949 | 2,170,462 | 2311 | 1421 | 93,206 | 19.3 | 100.0% | 5.6 |
| `gemini-4-neon-high` | `oneshot` | **3/3** | 369.3s | 89,171 | 103,642 | 2193 | 1296 | 72,534 | 16.7 | 100.0% | 5.2 |
| `gemini-4-neon-high` | `stirrup_fast` | **3/3** | 565.3s | 178,498 | 820,571 | 2201 | 1306 | 74,523 | 16.7 | 100.0% | 5.5 |
| `gemini-4-neon-xhigh` | `oneshot` | **3/3** | 444.0s | 115,874 | 178,407 | 2519 | 1576 | 70,472 | 16.7 | 100.0% | 2.8 |
| `gemini-4-neon-xhigh` | `stirrup_fast` | **3/3** | 683.3s | 230,060 | 1,492,966 | 2558 | 1586 | 71,513 | 16.7 | 100.0% | 2.9 |
| `gpt-6-astra` | `oneshot` | **2/3** | 137.5s | 52,758 | 72,973 | 74 | 2248 | 227,541 | 14.5 | 100.0% | 2.2 |
| `gpt-6-astra` | `stirrup_fast` | **3/3** | 250.7s | 64,587 | 447,168 | 75 | 356 | 236,158 | 14.3 | 100.0% | 3.7 |
| `gpt-6-sol` | `oneshot` | **3/3** | 83.8s | 46,226 | 52,341 | 71 | 2521 | 52,038 | 11.0 | 100.0% | 3.7 |
| `gpt-6-sol` | `stirrup_fast` | **3/3** | 287.9s | 57,623 | 474,194 | 71 | 2521 | 52,046 | 11.0 | 100.0% | 2.8 |
| `gpt-6.2-astra` | `oneshot` | **3/3** | 143.7s | 48,852 | 54,968 | 32 | 555 | 175,557 | 13.7 | 100.0% | 1.8 |
| `gpt-6.2-astra` | `stirrup_fast` | **3/3** | 348.1s | 93,204 | 512,605 | 39 | 501 | 184,670 | 13.7 | 100.0% | 2.6 |
| `kimi-k3.1-pro` | `oneshot` | **3/3** | 453.6s | 66,271 | 72,671 | 589 | 1595 | 108,502 | 14.0 | 99.9% | 3.1 |
| `kimi-k3.1-pro` | `stirrup_fast` | **3/3** | 805.9s | 97,629 | 634,375 | 621 | 327 | 108,744 | 14.0 | 99.9% | 3.6 |
| `qwen3.8-flash` | `oneshot` | **1/3** | 668.9s | 88,030 | 124,894 | 1432 | 451 | 71,392 | 15.0 | 100.0% | 0.7 |
| `qwen3.8-flash` | `stirrup_fast` | **2/3** | 930.2s | 148,078 | 680,899 | 2048 | 314 | 88,421 | 13.0 | 100.0% | 3.5 |
| `qwen4-max` | `oneshot` | **3/3** | 217.1s | 40,502 | 56,118 | 897 | 431 | 55,330 | 14.3 | 100.0% | 6.7 |
| `qwen4-max` | `stirrup_fast` | **3/3** | 355.9s | 65,961 | 315,049 | 897 | 429 | 55,310 | 14.3 | 100.0% | 5.9 |

## Per-Case Breakdown

| Case ID | Domain | Model | Mode | Valid | Gen Time | Turns (Repairs) | New / Total Tokens | Lines | Meshes (Tris) | Ego Move (1s) | Semantic Classes |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `D2_elevated_highway` | driving | `claude-haiku-5-5` | `oneshot` | PASS | 258.4s | 4 (0) | 81,300 / 81,300 | 1150 | 152 (108,010) | 14.98m | 13 (building, car, column, railing, road) |
| `D2_elevated_highway` | driving | `claude-haiku-5-5` | `stirrup_fast` | PASS | 412.8s | 14 (2) | 627,225 / 627,225 | 1159 | 150 (108,202) | 14.98m | 13 (building, car, column, railing, road) |
| `D2_elevated_highway` | driving | `claude-opus-5-5` | `oneshot` | PASS | 554.9s | 4 (0) | 190,444 / 190,444 | 1031 | 340 (57,684) | 14.98m | 13 (bridge, building, car, column, road) |
| `D2_elevated_highway` | driving | `claude-opus-5-5` | `stirrup_fast` | PASS | 888.7s | 15 (2) | 1,016,036 / 1,016,036 | 1052 | 343 (59,400) | 14.98m | 13 (bridge, building, car, column, road) |
| `D2_elevated_highway` | driving | `claude-sonnet-5-5` | `oneshot` | FAIL | 315.8s | 3 (0) | 89,969 / 89,969 | 1269 | 0 (0) | 0.00m | 0 |
| `D2_elevated_highway` | driving | `claude-sonnet-5-5` | `stirrup_fast` | PASS | 475.4s | 14 (1) | 864,302 / 864,302 | 1278 | 202 (95,686) | 15.17m | 13 (bridge, building, car, mountain, pier) |
| `D2_elevated_highway` | driving | `deepseek-v4-pro` | `oneshot` | FAIL | 1111.6s | 3 (0) | 90,023 / 99,751 | 973 | 0 (0) | 0.00m | 0 |
| `D2_elevated_highway` | driving | `deepseek-v4-pro` | `stirrup_fast` | PASS | 1446.4s | 15 (1) | 131,152 / 293,200 | 972 | 529 (61,412) | 9.81m | 12 (bridge, building, car, column, road) |
| `D2_elevated_highway` | driving | `deepseek-v4.1-flash` | `oneshot` | PASS | 199.4s | 6 (0) | 98,426 / 241,914 | 621 | 268 (22,870) | 15.04m | 10 (bridge, building, car, column, road) |
| `D2_elevated_highway` | driving | `deepseek-v4.1-flash` | `stirrup_fast` | PASS | 253.1s | 13 (1) | 142,733 / 610,061 | 623 | 268 (22,870) | 15.04m | 10 (bridge, building, car, column, road) |
| `D2_elevated_highway` | driving | `gemini-4-argon` | `oneshot` | PASS | 267.6s | 4 (0) | 30,992 / 38,666 | 1460 | 803 (33,754) | 15.01m | 12 (bridge, building, car, column, railing) |
| `D2_elevated_highway` | driving | `gemini-4-argon` | `stirrup_fast` | PASS | 374.0s | 12 (1) | 73,191 / 267,568 | 1462 | 803 (33,754) | 15.01m | 12 (bridge, building, car, column, railing) |
| `D2_elevated_highway` | driving | `gemini-4-carbon-high` | `oneshot` | FAIL | 731.0s | 2 (0) | 110,627 / 118,499 | 2157 | 0 (0) | 0.00m | 0 |
| `D2_elevated_highway` | driving | `gemini-4-carbon-high` | `stirrup_fast` | PASS | 1089.0s | 16 (2) | 310,892 / 2,132,170 | 2148 | 1106 (49,632) | 15.00m | 14 (bridge, building, car, fence, grass) |
| `D2_elevated_highway` | driving | `gemini-4-neon-high` | `oneshot` | PASS | 372.0s | 2 (0) | 91,043 / 98,922 | 2187 | 1205 (66,662) | 14.98m | 14 (bridge, building, car, column, grass) |
| `D2_elevated_highway` | driving | `gemini-4-neon-high` | `stirrup_fast` | PASS | 674.0s | 9 (1) | 175,994 / 802,301 | 2185 | 1185 (66,314) | 15.00m | 14 (bridge, building, car, column, grass) |
| `D2_elevated_highway` | driving | `gemini-4-neon-xhigh` | `oneshot` | PASS | 472.0s | 3 (0) | 117,567 / 179,949 | 2458 | 1071 (43,966) | 15.00m | 14 (bridge, building, car, column, grass) |
| `D2_elevated_highway` | driving | `gemini-4-neon-xhigh` | `stirrup_fast` | PASS | 788.0s | 15 (2) | 253,419 / 1,785,356 | 2489 | 1041 (44,430) | 15.00m | 14 (bridge, building, car, column, grass) |
| `D2_elevated_highway` | driving | `gpt-6-astra` | `oneshot` | PASS | 117.5s | 4 (0) | 51,676 / 79,770 | 58 | 1420 (358,224) | 15.00m | 12 (bridge, building, car, column, road) |
| `D2_elevated_highway` | driving | `gpt-6-astra` | `stirrup_fast` | PASS | 278.2s | 12 (1) | 63,313 / 500,912 | 60 | 392 (358,224) | 15.00m | 12 (bridge, building, car, column, road) |
| `D2_elevated_highway` | driving | `gpt-6-sol` | `oneshot` | PASS | 67.3s | 3 (0) | 47,692 / 53,823 | 64 | 1552 (25,922) | 15.04m | 9 (bridge, building, car, column, road) |
| `D2_elevated_highway` | driving | `gpt-6-sol` | `stirrup_fast` | PASS | 406.9s | 14 (1) | 57,668 / 391,350 | 64 | 1554 (25,946) | 15.04m | 9 (bridge, building, car, column, road) |
| `D2_elevated_highway` | driving | `gpt-6.2-astra` | `oneshot` | PASS | 105.9s | 3 (0) | 48,420 / 54,551 | 32 | 1147 (148,506) | 15.02m | 12 (bridge, building, car, pier, railing) |
| `D2_elevated_highway` | driving | `gpt-6.2-astra` | `stirrup_fast` | PASS | 266.1s | 12 (2) | 61,721 / 507,127 | 37 | 962 (149,390) | 14.99m | 12 (bridge, building, car, pier, railing) |
| `D2_elevated_highway` | driving | `kimi-k3.1-pro` | `oneshot` | PASS | 692.7s | 3 (0) | 65,976 / 72,376 | 712 | 264 (87,943) | 15.03m | 13 (bridge, building, car, column, road) |
| `D2_elevated_highway` | driving | `kimi-k3.1-pro` | `stirrup_fast` | PASS | 1203.0s | 11 (1) | 101,345 / 498,913 | 777 | 179 (88,671) | 14.97m | 13 (bridge, building, car, column, road) |
| `D2_elevated_highway` | driving | `qwen3.8-flash` | `oneshot` | FAIL | 809.1s | 4 (0) | 93,893 / 129,221 | 1115 | 0 (0) | 0.00m | 0 |
| `D2_elevated_highway` | driving | `qwen3.8-flash` | `stirrup_fast` | PASS | 1193.3s | 14 (2) | 181,761 / 749,057 | 1025 | 197 (105,738) | 13.63m | 11 (building, car, pier, road, signboard) |
| `D2_elevated_highway` | driving | `qwen4-max` | `oneshot` | PASS | 292.1s | 3 (0) | 44,833 / 60,449 | 802 | 302 (54,322) | 15.00m | 13 (bridge, building, car, column, railing) |
| `D2_elevated_highway` | driving | `qwen4-max` | `stirrup_fast` | PASS | 498.8s | 12 (2) | 73,269 / 356,405 | 802 | 302 (54,322) | 15.01m | 13 (bridge, building, car, column, railing) |
| `G1_cyberpunk_megacity` | open_game | `claude-haiku-5-5` | `oneshot` | PASS | 211.8s | 2 (0) | 43,228 / 43,228 | 630 | 1247 (18,464) | 3.13m | 12 (airplane, box, bridge, building, car) |
| `G1_cyberpunk_megacity` | open_game | `claude-haiku-5-5` | `stirrup_fast` | PASS | 422.7s | 14 (2) | 551,281 / 551,281 | 682 | 2016 (27,512) | 3.13m | 13 (airplane, box, bridge, building, car) |
| `G1_cyberpunk_megacity` | open_game | `claude-opus-5-5` | `oneshot` | PASS | 255.9s | 2 (0) | 34,021 / 34,021 | 589 | 2399 (54,730) | 3.06m | 12 (airplane, bridge, building, car, fence) |
| `G1_cyberpunk_megacity` | open_game | `claude-opus-5-5` | `stirrup_fast` | PASS | 435.0s | 8 (1) | 219,427 / 219,427 | 590 | 2399 (54,730) | 3.06m | 12 (airplane, bridge, building, car, fence) |
| `G1_cyberpunk_megacity` | open_game | `claude-sonnet-5-5` | `oneshot` | PASS | 284.8s | 2 (0) | 44,337 / 44,337 | 552 | 1186 (30,590) | 0.37m | 15 (airplane, box, bridge, building, car) |
| `G1_cyberpunk_megacity` | open_game | `claude-sonnet-5-5` | `stirrup_fast` | PASS | 440.9s | 14 (1) | 557,085 / 557,085 | 639 | 1228 (34,016) | 2.28m | 16 (airplane, box, bridge, building, car) |
| `G1_cyberpunk_megacity` | open_game | `deepseek-v4-pro` | `oneshot` | FAIL | 1002.1s | 4 (0) | 87,565 / 132,877 | 1102 | 0 (0) | 0.00m | 0 |
| `G1_cyberpunk_megacity` | open_game | `deepseek-v4-pro` | `stirrup_fast` | FAIL | 1630.8s | 14 (1) | 141,399 / 815,191 | 1102 | 0 (0) | 0.00m | 0 |
| `G1_cyberpunk_megacity` | open_game | `deepseek-v4.1-flash` | `oneshot` | PASS | 207.2s | 6 (0) | 89,783 / 220,727 | 1057 | 675 (19,306) | 3.11m | 15 (airplane, bridge, building, car, column) |
| `G1_cyberpunk_megacity` | open_game | `deepseek-v4.1-flash` | `stirrup_fast` | PASS | 319.8s | 13 (1) | 161,657 / 616,441 | 1062 | 675 (19,306) | 3.11m | 15 (airplane, bridge, building, car, column) |
| `G1_cyberpunk_megacity` | open_game | `gemini-4-argon` | `oneshot` | PASS | 271.9s | 2 (0) | 28,786 / 28,786 | 1646 | 1166 (19,492) | 3.20m | 11 (airplane, bridge, building, car, fence) |
| `G1_cyberpunk_megacity` | open_game | `gemini-4-argon` | `stirrup_fast` | PASS | 303.3s | 5 (0) | 54,841 / 105,148 | 1646 | 1166 (19,492) | 3.20m | 11 (airplane, bridge, building, car, fence) |
| `G1_cyberpunk_megacity` | open_game | `gemini-4-carbon-high` | `oneshot` | PASS | 604.0s | 3 (0) | 100,335 / 146,590 | 2141 | 1660 (43,376) | 3.20m | 23 (airplane, bench, box, bridge, building) |
| `G1_cyberpunk_megacity` | open_game | `gemini-4-carbon-high` | `stirrup_fast` | PASS | 1113.0s | 19 (2) | 258,093 / 2,332,295 | 2176 | 1672 (43,520) | 3.20m | 23 (airplane, bench, box, bridge, building) |
| `G1_cyberpunk_megacity` | open_game | `gemini-4-neon-high` | `oneshot` | PASS | 314.0s | 3 (0) | 66,583 / 94,254 | 2000 | 1332 (53,358) | 3.15m | 20 (airplane, bench, box, bridge, building) |
| `G1_cyberpunk_megacity` | open_game | `gemini-4-neon-high` | `stirrup_fast` | PASS | 452.0s | 10 (1) | 162,403 / 602,591 | 2009 | 1378 (54,790) | 3.15m | 20 (airplane, bench, box, bridge, building) |
| `G1_cyberpunk_megacity` | open_game | `gemini-4-neon-xhigh` | `oneshot` | PASS | 382.0s | 3 (0) | 109,003 / 171,639 | 2534 | 1697 (41,598) | 3.17m | 19 (airplane, bench, box, bridge, building) |
| `G1_cyberpunk_megacity` | open_game | `gemini-4-neon-xhigh` | `stirrup_fast` | PASS | 602.0s | 13 (2) | 210,240 / 1,362,015 | 2583 | 1725 (42,734) | 3.17m | 19 (airplane, bench, box, bridge, building) |
| `G1_cyberpunk_megacity` | open_game | `gpt-6-astra` | `oneshot` | PASS | 156.3s | 3 (0) | 53,478 / 59,892 | 100 | 3076 (96,858) | 2.75m | 17 (airplane, box, bridge, building, car) |
| `G1_cyberpunk_megacity` | open_game | `gpt-6-astra` | `stirrup_fast` | PASS | 283.1s | 10 (1) | 66,450 / 386,708 | 101 | 561 (96,858) | 2.90m | 17 (airplane, box, bridge, building, car) |
| `G1_cyberpunk_megacity` | open_game | `gpt-6-sol` | `oneshot` | PASS | 106.4s | 3 (0) | 48,862 / 54,971 | 81 | 4280 (55,150) | 3.10m | 11 (airplane, bridge, building, car, fence) |
| `G1_cyberpunk_megacity` | open_game | `gpt-6-sol` | `stirrup_fast` | PASS | 243.6s | 12 (2) | 60,908 / 506,724 | 81 | 4280 (55,150) | 3.10m | 11 (airplane, bridge, building, car, fence) |
| `G1_cyberpunk_megacity` | open_game | `gpt-6.2-astra` | `oneshot` | PASS | 129.5s | 3 (0) | 49,552 / 55,661 | 33 | 366 (167,632) | 3.00m | 15 (airplane, box, bridge, building, car) |
| `G1_cyberpunk_megacity` | open_game | `gpt-6.2-astra` | `stirrup_fast` | PASS | 355.0s | 12 (2) | 114,891 / 519,883 | 40 | 373 (193,752) | 3.00m | 15 (airplane, box, bridge, building, car) |
| `G1_cyberpunk_megacity` | open_game | `kimi-k3.1-pro` | `oneshot` | PASS | 224.3s | 3 (0) | 57,410 / 63,810 | 447 | 4110 (136,929) | 3.20m | 14 (airplane, box, bridge, building, car) |
| `G1_cyberpunk_megacity` | open_game | `kimi-k3.1-pro` | `stirrup_fast` | PASS | 489.5s | 14 (1) | 86,419 / 714,387 | 473 | 391 (136,929) | 3.23m | 14 (airplane, box, bridge, building, car) |
| `G1_cyberpunk_megacity` | open_game | `qwen3.8-flash` | `oneshot` | PASS | 392.5s | 4 (0) | 58,488 / 93,304 | 1313 | 451 (71,392) | 3.14m | 15 (box, bridge, building, car, column) |
| `G1_cyberpunk_megacity` | open_game | `qwen3.8-flash` | `stirrup_fast` | PASS | 690.6s | 14 (1) | 97,925 / 576,645 | 1316 | 431 (71,104) | 3.03m | 15 (box, bridge, building, car, column) |
| `G1_cyberpunk_megacity` | open_game | `qwen4-max` | `oneshot` | PASS | 172.2s | 3 (0) | 35,692 / 51,308 | 995 | 608 (27,550) | 3.15m | 18 (airplane, box, bridge, building, car) |
| `G1_cyberpunk_megacity` | open_game | `qwen4-max` | `stirrup_fast` | PASS | 317.2s | 11 (2) | 62,836 / 325,748 | 995 | 603 (27,490) | 3.12m | 18 (airplane, box, bridge, building, car) |
| `R3_alpine_village` | roaming | `claude-haiku-5-5` | `oneshot` | PASS | 400.3s | 6 (0) | 151,937 / 151,937 | 1506 | 466 (196,516) | 1.98m | 21 (bench, box, bridge, building, fence) |
| `R3_alpine_village` | roaming | `claude-haiku-5-5` | `stirrup_fast` | PASS | 541.6s | 14 (0) | 663,972 / 663,972 | 1507 | 466 (196,534) | 1.98m | 21 (bench, box, bridge, building, fence) |
| `R3_alpine_village` | roaming | `claude-opus-5-5` | `oneshot` | PASS | 714.0s | 4 (0) | 264,251 / 264,251 | 1643 | 1075 (119,090) | 1.98m | 18 (bench, box, bridge, building, fence) |
| `R3_alpine_village` | roaming | `claude-opus-5-5` | `stirrup_fast` | PASS | 1015.4s | 15 (1) | 665,579 / 665,579 | 1645 | 1075 (119,090) | 1.98m | 18 (bench, box, bridge, building, fence) |
| `R3_alpine_village` | roaming | `claude-sonnet-5-5` | `oneshot` | FAIL | 486.1s | 3 (0) | 81,023 / 81,023 | 1443 | 0 (0) | 0.00m | 0 |
| `R3_alpine_village` | roaming | `claude-sonnet-5-5` | `stirrup_fast` | PASS | 646.8s | 14 (1) | 752,738 / 752,738 | 2852 | 211 (113,206) | 1.94m | 17 (bench, box, bridge, building, fence) |
| `R3_alpine_village` | roaming | `deepseek-v4-pro` | `oneshot` | FAIL | 2777.5s | 6 (0) | 114,267 / 160,091 | 1467 | 0 (0) | 0.00m | 0 |
| `R3_alpine_village` | roaming | `deepseek-v4-pro` | `stirrup_fast` | FAIL | 3141.6s | 14 (0) | 157,306 / 620,666 | 1470 | 0 (0) | 0.00m | 0 |
| `R3_alpine_village` | roaming | `deepseek-v4.1-flash` | `oneshot` | PASS | 275.8s | 6 (0) | 141,577 / 312,201 | 1135 | 410 (92,670) | 2.32m | 14 (bridge, building, fence, mountain, person) |
| `R3_alpine_village` | roaming | `deepseek-v4.1-flash` | `stirrup_fast` | PASS | 332.4s | 14 (0) | 174,413 / 468,557 | 1135 | 410 (92,670) | 2.32m | 14 (bridge, building, fence, mountain, person) |
| `R3_alpine_village` | roaming | `gemini-4-argon` | `oneshot` | PASS | 285.9s | 2 (0) | 25,550 / 27,691 | 1519 | 593 (67,608) | 2.01m | 13 (bridge, building, fence, grass, mountain) |
| `R3_alpine_village` | roaming | `gemini-4-argon` | `stirrup_fast` | PASS | 386.5s | 9 (1) | 89,545 / 220,366 | 1524 | 593 (69,288) | 2.01m | 13 (bridge, building, fence, grass, mountain) |
| `R3_alpine_village` | roaming | `gemini-4-carbon-high` | `oneshot` | PASS | 833.0s | 2 (0) | 121,262 / 129,120 | 2608 | 1484 (174,312) | 2.00m | 21 (bench, box, bridge, building, earth) |
| `R3_alpine_village` | roaming | `gemini-4-carbon-high` | `stirrup_fast` | PASS | 1188.0s | 15 (1) | 258,864 / 2,046,921 | 2609 | 1485 (186,468) | 2.00m | 21 (bench, box, bridge, building, earth) |
| `R3_alpine_village` | roaming | `gemini-4-neon-high` | `oneshot` | PASS | 422.0s | 2 (0) | 109,888 / 117,751 | 2393 | 1352 (97,584) | 2.01m | 16 (bench, box, bridge, building, fence) |
| `R3_alpine_village` | roaming | `gemini-4-neon-high` | `stirrup_fast` | PASS | 570.0s | 10 (1) | 197,099 / 1,056,821 | 2408 | 1355 (102,465) | 2.01m | 16 (bench, box, bridge, building, fence) |
| `R3_alpine_village` | roaming | `gemini-4-neon-xhigh` | `oneshot` | PASS | 478.0s | 3 (0) | 121,054 / 183,635 | 2565 | 1960 (125,852) | 2.01m | 17 (bench, box, bridge, building, fence) |
| `R3_alpine_village` | roaming | `gemini-4-neon-xhigh` | `stirrup_fast` | PASS | 660.0s | 12 (1) | 226,523 / 1,331,527 | 2602 | 1992 (127,376) | 2.01m | 17 (bench, box, bridge, building, fence) |
| `R3_alpine_village` | roaming | `gpt-6-astra` | `oneshot` | FAIL | 138.6s | 4 (0) | 53,121 / 79,257 | 64 | 0 (0) | 0.00m | 0 |
| `R3_alpine_village` | roaming | `gpt-6-astra` | `stirrup_fast` | PASS | 190.9s | 11 (2) | 64,000 / 453,884 | 64 | 115 (253,394) | 2.00m | 14 (bench, bridge, building, fence, grass) |
| `R3_alpine_village` | roaming | `gpt-6-sol` | `oneshot` | PASS | 77.8s | 3 (0) | 42,124 / 48,231 | 69 | 1730 (75,044) | 2.01m | 13 (bridge, building, earth, fence, mountain) |
| `R3_alpine_village` | roaming | `gpt-6-sol` | `stirrup_fast` | PASS | 213.3s | 14 (2) | 54,294 / 524,510 | 69 | 1730 (75,044) | 2.01m | 13 (bridge, building, earth, fence, mountain) |
| `R3_alpine_village` | roaming | `gpt-6.2-astra` | `oneshot` | PASS | 195.6s | 4 (0) | 48,586 / 54,693 | 31 | 153 (210,534) | 2.02m | 14 (bridge, building, fence, grass, mountain) |
| `R3_alpine_village` | roaming | `gpt-6.2-astra` | `stirrup_fast` | PASS | 423.1s | 13 (2) | 103,000 / 510,806 | 39 | 167 (210,868) | 2.02m | 14 (bridge, building, fence, grass, mountain) |
| `R3_alpine_village` | roaming | `kimi-k3.1-pro` | `oneshot` | PASS | 444.0s | 3 (0) | 75,428 / 81,828 | 609 | 411 (100,634) | 1.97m | 15 (bench, bridge, building, fence, mountain) |
| `R3_alpine_village` | roaming | `kimi-k3.1-pro` | `stirrup_fast` | PASS | 725.3s | 13 (1) | 105,123 / 689,827 | 612 | 411 (100,634) | 1.97m | 15 (bench, bridge, building, fence, mountain) |
| `R3_alpine_village` | roaming | `qwen3.8-flash` | `oneshot` | FAIL | 805.0s | 5 (0) | 111,709 / 152,157 | 1868 | 0 (0) | 0.00m | 0 |
| `R3_alpine_village` | roaming | `qwen3.8-flash` | `stirrup_fast` | FAIL | 906.7s | 14 (1) | 164,548 / 716,996 | 3803 | 0 (0) | 0.00m | 0 |
| `R3_alpine_village` | roaming | `qwen4-max` | `oneshot` | PASS | 187.0s | 3 (0) | 40,982 / 56,598 | 894 | 383 (84,118) | 1.56m | 12 (bridge, building, fence, mountain, person) |
| `R3_alpine_village` | roaming | `qwen4-max` | `stirrup_fast` | PASS | 251.7s | 9 (1) | 61,779 / 262,995 | 894 | 383 (84,118) | 1.61m | 12 (bridge, building, fence, mountain, person) |
