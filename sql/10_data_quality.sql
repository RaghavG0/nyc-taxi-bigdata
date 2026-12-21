-- Q10. Warehouse data-quality checks (should return 0 violations everywhere).
SELECT
  COUNT(*)                                               AS rows_total,
  COUNT(DISTINCT id)                                     AS distinct_ids,
  COUNTIF(trip_duration <= 0 OR trip_duration >= 7200)   AS bad_duration,
  COUNTIF(passenger_count NOT BETWEEN 1 AND 6)           AS bad_passengers,
  COUNTIF(speed_kmph <= 1 OR speed_kmph >= 100)          AS bad_speed,
  COUNTIF(pickup_date != DATE(pickup_datetime))          AS bad_partition_key,
  COUNTIF(temperature IS NULL)                           AS missing_weather,
  MIN(pickup_date)                                       AS min_date,
  MAX(pickup_date)                                       AS max_date
FROM `${TRIPS}`
WHERE pickup_date BETWEEN DATE '${START_DATE}' AND DATE '${END_DATE}'
