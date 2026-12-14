using System.ComponentModel;
using System.Windows;
using System.Windows.Controls;
using PcCompatLauncher.ViewModels;

namespace PcCompatLauncher;

public partial class MainWindow : Window
{
    private readonly MainViewModel _viewModel;

    public MainWindow()
    {
        InitializeComponent();
        _viewModel = new MainViewModel(Dispatcher);
        DataContext = _viewModel;
    }

    private void OnGamesMouseDoubleClick(object sender, System.Windows.Input.MouseButtonEventArgs e)
    {
        if (_viewModel.LaunchCommand.CanExecute(null))
        {
            _viewModel.LaunchCommand.Execute(null);
        }
    }

    private void OnConsoleTextChanged(object sender, TextChangedEventArgs e)
    {
        if (sender is TextBox box)
        {
            box.ScrollToEnd();
        }
    }

    protected override void OnClosing(CancelEventArgs e)
    {
        _viewModel.Dispose();
        base.OnClosing(e);
    }
}
