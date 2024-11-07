library(readr)
setwd("~/Seafile/Master/thesis-experiments")
data <- read_csv('results_halfgauss.csv', na = c("", "NA", "None"))

library(tidyr)
data_tidy <- data %>%
    separate_wider_delim(cols=label, delim = '-', names = c('Problem', 'ID')) %>% 
    group_by(ID)

nnls <- data_tidy %>% filter(Problem == 'NNLS') %>% mutate(Problem = NULL)
nnls_reg <- data_tidy %>% filter(Problem == 'NNLS_reg') %>% mutate(Problem = NULL)
klo <- data_tidy %>% filter(Problem == 'KLO') %>% mutate(Problem = NULL)
klo_reg <- data_tidy %>% filter(Problem == 'KLO_reg') %>% mutate(Problem = NULL)

library(ggplot2)

nnls %>% ggplot(aes(x=method, y=x_prime_diff)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('FRE')
nnls %>% ggplot(aes(x=method, y=process_time)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('Execution time')

nnls_reg %>% ggplot(aes(x=method, y=x_prime_diff)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('FRE')
nnls_reg %>% ggplot(aes(x=method, y=process_time)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('Execution time')

klo %>% ggplot(aes(x=method, y=x_prime_diff)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('FRE')
klo %>% ggplot(aes(x=method, y=process_time)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('Execution time')

klo_reg %>% ggplot(aes(x=method, y=x_prime_diff)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('FRE')
klo_reg %>% ggplot(aes(x=method, y=process_time)) + scale_y_log10() + 
    geom_boxplot(fill='#A4A4A4') + ylab('Execution time')
