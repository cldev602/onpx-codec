// SPDX-License-Identifier: BSD-3-Clause
using System;
using System.IO;
using System.Diagnostics;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Security.Cryptography;
using Microsoft.Win32;
class Viewer : Window {
    TextBlock label = new TextBlock(),info=new TextBlock(),empty=new TextBlock();
    Button save,open;
    ScrollViewer scroll = new ScrollViewer();
    Image picture = new Image();
    byte[] png;
    string name;
    bool working,auto=true;
    double scale=1;
    static SolidColorBrush Ink(string value){return new SolidColorBrush((Color)ColorConverter.ConvertFromString(value));}
    static Button Add(Panel p,string text,Action go,bool accent){
        var b=new Button{Content=text,Padding=new Thickness(14,7,14,7),Margin=new Thickness(3,0,3,0),Background=Ink(accent?"#54E3C2":"#E1EAF1"),BorderThickness=new Thickness(0),Foreground=Ink("#0F2132"),Cursor=System.Windows.Input.Cursors.Hand};
        b.Click+=delegate{go();};p.Children.Add(b);return b;
    }
    Viewer(){
        Title="ONPX Viewer";Width=980;Height=700;MinWidth=650;MinHeight=340;
        WindowStartupLocation=WindowStartupLocation.CenterScreen;Background=Ink("#101821");
        Foreground=Ink("#E2E9F1");FontFamily=new FontFamily("Segoe UI");FontSize=14;
        var layout=new DockPanel();Content=layout;
        var bar=new StackPanel{Orientation=Orientation.Horizontal,Margin=new Thickness(14)};
        DockPanel.SetDock(bar,Dock.Top);layout.Children.Add(bar);
        bar.Children.Add(new TextBlock{Text="ONPX",FontSize=20,FontWeight=FontWeights.Bold,Margin=new Thickness(6,1,18,0),Foreground=Ink("#54E3C2")});
        open=Add(bar,"Open",Choose,true);
        save=Add(bar,"Save PNG",Save,false);save.IsEnabled=false;
        Add(bar,"Fit",Fit,false);Add(bar,"−",()=>Zoom(scale/1.25),false);
        Add(bar,"100%",()=>Zoom(1),false);Add(bar,"+",()=>Zoom(scale*1.25),false);
        var foot=new DockPanel{Margin=new Thickness(20,11,20,13)};
        DockPanel.SetDock(foot,Dock.Bottom);layout.Children.Add(foot);
        DockPanel.SetDock(info,Dock.Right);foot.Children.Add(info);
        label.TextTrimming=TextTrimming.CharacterEllipsis;label.Text="Local files only  ·  __VERSION__";foot.Children.Add(label);
        var grid=new Grid{Background=Ink("#212D3A")};layout.Children.Add(grid);
        scroll.VerticalScrollBarVisibility=ScrollBarVisibility.Auto;scroll.HorizontalScrollBarVisibility=ScrollBarVisibility.Auto;
        grid.Children.Add(scroll);
        var checker=new DrawingGroup();
        using(var dc=checker.Open()){
            dc.DrawRectangle(Ink("#536171"),null,new Rect(0,0,24,24));
            dc.DrawRectangle(Ink("#455260"),null,new Rect(0,0,12,12));
            dc.DrawRectangle(Ink("#455260"),null,new Rect(12,12,12,12));
        }
        var brush=new DrawingBrush(checker){TileMode=TileMode.Tile,Viewport=new Rect(0,0,24,24),ViewportUnits=BrushMappingMode.Absolute};
        scroll.Content=new Border{Background=brush,HorizontalAlignment=HorizontalAlignment.Center,VerticalAlignment=VerticalAlignment.Center,Child=picture};
        empty.Text="Drop an ONPX file here or click Open";empty.FontSize=18;
        empty.HorizontalAlignment=HorizontalAlignment.Center;empty.VerticalAlignment=VerticalAlignment.Center;grid.Children.Add(empty);
        grid.SizeChanged+=delegate{if(auto) Fit();};
        AllowDrop=true;
        Drop+=delegate(object o,DragEventArgs e){var paths=e.Data.GetData(DataFormats.FileDrop) as string[];if(paths!=null&&paths.Length>0) LoadFile(paths[0]);};
        PreviewKeyDown+=delegate(object o,System.Windows.Input.KeyEventArgs e){
            if(e.Key==System.Windows.Input.Key.O && System.Windows.Input.Keyboard.Modifiers==System.Windows.Input.ModifierKeys.Control)Choose();
            if(e.Key==System.Windows.Input.Key.S && System.Windows.Input.Keyboard.Modifiers==System.Windows.Input.ModifierKeys.Control)Save();
        };
    }
    void Choose(){if(working)return;var dlg=new OpenFileDialog{Filter="ONPX images|*.onpx"};if(dlg.ShowDialog()==true)LoadFile(dlg.FileName);}
    void Fit(){if(picture.Source==null)return;var b=(BitmapSource)picture.Source;Zoom(Math.Min((scroll.ActualWidth-4)/b.PixelWidth,(scroll.ActualHeight-4)/b.PixelHeight));auto=true;}
    void Zoom(double s){
        if(picture.Source==null)return;
        var b=(BitmapSource)picture.Source;auto=false;scale=Math.Max(.01,Math.Min(12,s));
        picture.Width=scale*b.PixelWidth;picture.Height=scale*b.PixelHeight;
        RenderOptions.SetBitmapScalingMode(picture,scale>1?BitmapScalingMode.NearestNeighbor:BitmapScalingMode.HighQuality);
        info.Text=String.Format("  {0} × {1}   ·   {2:0.#}%",b.PixelWidth,b.PixelHeight,100*scale);
    }
    static byte[] Decode(string input){
        string tool=Path.Combine(AppDomain.CurrentDomain.BaseDirectory,"__BIN__","onpx.exe");
        using(var sha=SHA256.Create())using(var exe=File.OpenRead(tool)){
            if(BitConverter.ToString(sha.ComputeHash(exe)).Replace("-","").ToLowerInvariant()!="__HASH__") throw new IOException("The decoder does not match this viewer. Extract the complete ZIP.");
        }
        // Stream the verified PNG over stdout. Viewing does not create a file.
        var opt=new ProcessStartInfo(tool,"preview \""+input+"\""){
            CreateNoWindow=true,UseShellExecute=false,RedirectStandardOutput=true,
            WorkingDirectory=Path.GetDirectoryName(tool)
        };
        using(var p=Process.Start(opt))
        using(var data=new MemoryStream()){
            var copy=p.StandardOutput.BaseStream.CopyToAsync(data);
            if(!p.WaitForExit(120000)){
                p.Kill();p.WaitForExit();throw new IOException("Decoding timed out.");
            }
            copy.GetAwaiter().GetResult();
            if(p.ExitCode!=0)throw new IOException("Invalid or unsupported ONPX file.");
            return data.ToArray();
        }
    }
    void SetImage(byte[] b,string path){
        var bm=new BitmapImage();
        using(var ms=new MemoryStream(b)){
            bm.BeginInit();bm.CacheOption=BitmapCacheOption.OnLoad;bm.StreamSource=ms;bm.EndInit();bm.Freeze();
        }
        png=b;name=Path.GetFileName(path);
        empty.Visibility=Visibility.Collapsed;picture.Source=bm;label.Text=name;Title=name+"  ·  ONPX Viewer";Fit();
    }
    async void LoadFile(string path){
        if(working)return;
        working=true;save.IsEnabled=false;open.IsEnabled=false;
        try {
            path=Path.GetFullPath(path);
            if(!String.Equals(Path.GetExtension(path),".onpx",StringComparison.OrdinalIgnoreCase))throw new IOException("Select an .onpx file.");
            label.Text="Decoding…";SetImage(await Task.Run(()=>Decode(path)),path);
        }catch(Exception ex){label.Text=name??"Cannot open this file.";MessageBox.Show(ex.Message,"ONPX Viewer");}
        finally{working=false;open.IsEnabled=true;save.IsEnabled=png!=null;}
    }
    void Save(){
        if(png==null||working)return;
        var dlg=new SaveFileDialog{FileName=Path.ChangeExtension(name,".png"),Filter="PNG|*.png",OverwritePrompt=true};
        if(dlg.ShowDialog()==true)try{File.WriteAllBytes(dlg.FileName,png);}catch(Exception e){MessageBox.Show(e.Message);}
    }
    [STAThread] static int Main(string[] args){
        try{
            var view=new Viewer();
            if(args.Length==3&&args[0]=="--check"){
                view.Measure(new Size(960,660));view.Arrange(new Rect(0,0,960,660));
                view.SetImage(Decode(Path.GetFullPath(args[1])),args[1]);view.Zoom(1);view.Fit();
                if(view.picture.Source==null||view.picture.Width<=0)return 2;
                using(var f=new FileStream(args[2],FileMode.CreateNew))f.Write(view.png,0,view.png.Length);
                return 0;
            }
            if(args.Length>0)view.Loaded+=delegate{view.LoadFile(args[0]);};
            return new Application().Run(view);
        }catch(Exception x){if(args.Length<1||args[0]!="--check")MessageBox.Show(x.Message,"ONPX Viewer");return 1;}
    }
}
