library(readr)
#setwd("~/Seafile/Master/thesis-experiments")
data <- read_csv('iterations_P2.csv')

keys <- c('GDWolfe', 'BFGS', 'L-BFGS', 'NewtonWolfe')

data %>% 
    filter(x0 == '[0 0]') %>%
    filter(method %in% keys) %>% 
    ggplot(aes(x = k, y = xk_fre, group=method, color=method)) + 
    geom_line() + scale_y_log10() + ylab('FRE') + ggtitle('x0 = [0 0]') +
    theme(legend.position=c(0.91,0.85)) + theme_bw()

data %>% 
    filter(x0 == '[0 1]') %>%
    filter(method %in% keys) %>% 
    ggplot(aes(x = k, y = xk_fre, group=method, color=method)) + 
    geom_line() + scale_y_log10() + ylab('FRE') + ggtitle('x0 = [0 1]') +
    theme(legend.position=c(0.91,0.85)) + theme_bw()

data %>% 
    filter(x0 == '[1 0]') %>%
    filter(method %in% keys) %>% 
    ggplot(aes(x = k, y = xk_fre, group=method, color=method)) + 
    geom_line() + scale_y_log10() + ylab('FRE') + ggtitle('x0 = [1 0]') +
    theme(legend.position=c(0.91,0.85)) + theme_bw()

data %>% 
    filter(x0 == '[1 1]') %>%
    filter(method %in% keys) %>% 
    ggplot(aes(x = k, y = xk_fre, group=method, color=method)) + 
    geom_line() + scale_y_log10() + ylab('FRE') + ggtitle('x0 = [1 1]') +
    theme(legend.position=c(0.91,0.85)) + theme_bw()

data %>% 
    filter(x0 == '[8 8]') %>%
    filter(method %in% keys) %>% 
    ggplot(aes(x = k, y = xk_fre, group=method, color=method)) + 
    geom_line() + scale_y_log10() + ylab('FRE') + ggtitle('x0 = [8 8]') +
    theme(legend.position=c(0.91,0.85)) + theme_bw()

